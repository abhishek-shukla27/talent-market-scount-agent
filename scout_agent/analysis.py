"""Deterministic market statistics and batched LLM skill extraction."""

import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from scout_agent.brief import ConfidenceLevel
from scout_agent.llm import get_llm, invoke_with_retry

DEFAULT_BATCH_SIZE = 15

# Clear, documented thresholds computed strictly in Python from real posting counts.
HIGH_CONFIDENCE_MIN = 25
MEDIUM_CONFIDENCE_MIN = 10
CONFIDENCE_THRESHOLDS_DOC = (
    f"High: >= {HIGH_CONFIDENCE_MIN} postings (strong sample); "
    f"Medium: {MEDIUM_CONFIDENCE_MIN}-{HIGH_CONFIDENCE_MIN - 1} postings (partial evidence, share with caveat); "
    f"Low: < {MEDIUM_CONFIDENCE_MIN} postings (thin evidence, directional only)."
)

COUNTRY_CURRENCY_MAP = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "za": "ZAR",
    "nz": "NZD",
}

# Canonical skill alias table so spelling variants merge before per-posting deduplication.
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "t-sql": "T-SQL",
    "tsql": "T-SQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "tableau": "Tableau",
    "looker": "Looker",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "etl": "ETL",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "github": "GitHub",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful api": "REST APIs",
    "restful apis": "REST APIs",
    "graphql": "GraphQL",
    "sas": "SAS",
    "r": "R",
    "r programming": "R",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "pandas": "pandas",
    "numpy": "NumPy",
    "statistics": "Statistics",
    "data visualization": "Data Visualization",
    "data modelling": "Data Modeling",
    "data modeling": "Data Modeling",
}


class PostingSkills(BaseModel):
    """Skills extracted from a single posting in a batch."""

    posting_id: str = Field(description="The exact posting_id provided in the prompt.")
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct technical and domain skills explicitly requested in this posting.",
    )


class BatchAnalysisResult(BaseModel):
    """Structured output returned by the LLM for one batch of postings."""

    postings: list[PostingSkills] = Field(default_factory=list)
    key_themes: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="1 to 3 concise qualitative observations about demand, seniority, or domain trends in this batch.",
    )


def compute_confidence(supporting_count: int) -> ConfidenceLevel:
    """Assign High / Medium / Low confidence purely from supporting posting count."""
    if supporting_count >= HIGH_CONFIDENCE_MIN:
        return "High"
    if supporting_count >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def normalize_skill_name(raw_skill: str) -> str:
    """Canonicalize spelling variants (e.g. 'Postgres' -> 'PostgreSQL')."""
    cleaned = re.sub(r"\s+", " ", str(raw_skill or "").strip())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def _parse_created_dt(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 Adzuna timestamp into a UTC datetime, or None."""
    if not value:
        return None
    text = str(value).strip()
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _is_predicted_salary(posting: dict[str, Any]) -> bool:
    """Return True when Adzuna marked the salary as predicted/estimated."""
    val = posting.get("salary_is_predicted")
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def _to_annual_salary(
    posting: dict[str, Any], currency: str
) -> tuple[Optional[float], Optional[str]]:
    """Compute representative annual pay for one non-predicted posting.

    Returns (annual_amount, normalization_note). Excludes predicted or missing salaries.
    """
    if _is_predicted_salary(posting):
        return None, None

    smin = posting.get("salary_min")
    smax = posting.get("salary_max")

    nums: list[float] = []
    for raw in (smin, smax):
        if raw is None:
            continue
        try:
            num = float(raw)
            if num > 0:
                nums.append(num)
        except (TypeError, ValueError):
            continue

    if not nums:
        return None, None

    mid = sum(nums) / len(nums)
    desc = str(posting.get("description", "")).lower()

    # Normalize obvious hourly / monthly rates to annual without inventing figures.
    hourly_hint = any(tok in desc for tok in ("per hour", "/hr", "/hour", "an hour", "hourly"))
    monthly_hint = any(tok in desc for tok in ("per month", "/month", "/mo", "a month", "monthly"))

    if (currency != "INR" and mid < 200) or (hourly_hint and mid < 500):
        return mid * 2080.0, "hourly"
    if monthly_hint and ((currency == "INR" and mid < 500000) or (currency != "INR" and mid < 20000)):
        return mid * 12.0, "monthly"
    return mid, None


def compute_market_stats(
    postings: list[dict[str, Any]],
    *,
    country_code: str = "us",
    preferred_currency: Optional[str] = None,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute demand, recency, top employers, salary quartiles, and confidence in Python."""
    total_postings = len(postings)
    ref_now = now or datetime.now(timezone.utc)

    # Determine single target currency for all pay statistics.
    inferred_country = next(
        (str(p.get("country", "")).strip().lower() for p in postings if p.get("country")),
        country_code.strip().lower(),
    )
    currency = COUNTRY_CURRENCY_MAP.get(inferred_country, (preferred_currency or "USD").upper())

    # 1. Demand & recency
    last_7 = 0
    last_14 = 0
    last_30 = 0
    undated = 0
    parsed_dates: list[datetime] = []
    employer_counter: Counter[str] = Counter()

    for p in postings:
        company = str(p.get("company", "")).strip()
        if company and company.lower() not in {"unknown", "confidential", "n/a"}:
            employer_counter[company] += 1

        dt = _parse_created_dt(p.get("created"))
        if dt is None:
            undated += 1
        else:
            parsed_dates.append(dt)
            age_days = max(0.0, (ref_now - dt).total_seconds() / 86400.0)
            if age_days <= 7:
                last_7 += 1
            if age_days <= 14:
                last_14 += 1
            if age_days <= 30:
                last_30 += 1

    top_employers = [
        {"company": name, "count": count} for name, count in employer_counter.most_common(5)
    ]

    # 2. Compensation (exclude Adzuna predicted salaries; single annual currency)
    predicted_excluded_count = 0
    annual_salaries: list[float] = []
    hourly_converted = 0
    monthly_converted = 0

    for p in postings:
        if _is_predicted_salary(p):
            predicted_excluded_count += 1
            continue
        annual_val, norm_kind = _to_annual_salary(p, currency)
        if annual_val is not None:
            annual_salaries.append(annual_val)
            if norm_kind == "hourly":
                hourly_converted += 1
            elif norm_kind == "monthly":
                monthly_converted += 1

    disclosed_count = len(annual_salaries)
    disclosed_share_pct = round((disclosed_count / total_postings) * 100.0, 1) if total_postings else 0.0

    salary_notes: list[str] = []
    if hourly_converted:
        salary_notes.append(f"Annualized {hourly_converted} hourly posting(s) at 2,080 hrs/year.")
    if monthly_converted:
        salary_notes.append(f"Annualized {monthly_converted} monthly posting(s) at 12 months/year.")

    if disclosed_count == 0:
        salary_status = "none"
        salary_summary = {
            "status": salary_status,
            "currency": currency,
            "period": "annual",
            "disclosed_count": 0,
            "predicted_excluded_count": predicted_excluded_count,
            "disclosed_share_pct": 0.0,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "max": None,
            "notes": salary_notes
            + ["No non-predicted salary data disclosed in the fetched postings."],
        }
    elif disclosed_count < 3:
        salary_status = "insufficient"
        salary_summary = {
            "status": salary_status,
            "currency": currency,
            "period": "annual",
            "disclosed_count": disclosed_count,
            "predicted_excluded_count": predicted_excluded_count,
            "disclosed_share_pct": disclosed_share_pct,
            "min": round(min(annual_salaries)),
            "q1": None,
            "median": round(statistics.median(annual_salaries)),
            "q3": None,
            "max": round(max(annual_salaries)),
            "notes": salary_notes
            + [
                f"Little non-predicted salary data ({disclosed_count} posting(s)); "
                "quartiles cannot be computed reliably."
            ],
        }
    else:
        salary_status = "ok"
        quartiles = statistics.quantiles(annual_salaries, n=4, method="inclusive")
        salary_summary = {
            "status": salary_status,
            "currency": currency,
            "period": "annual",
            "disclosed_count": disclosed_count,
            "predicted_excluded_count": predicted_excluded_count,
            "disclosed_share_pct": disclosed_share_pct,
            "min": round(min(annual_salaries)),
            "q1": round(quartiles[0]),
            "median": round(statistics.median(annual_salaries)),
            "q3": round(quartiles[2]),
            "max": round(max(annual_salaries)),
            "notes": salary_notes,
        }

    # 3. Confidence tags assigned in Python from real counts
    confidence = {
        "demand": compute_confidence(total_postings),
        "compensation": compute_confidence(disclosed_count),
        "skills": compute_confidence(total_postings),
        "employers": compute_confidence(total_postings),
    }

    return {
        "total_postings": total_postings,
        "recency": {
            "posted_last_7_days": last_7,
            "posted_last_14_days": last_14,
            "posted_last_30_days": last_30,
            "undated_count": undated,
            "newest_date": max(parsed_dates).date().isoformat() if parsed_dates else None,
            "oldest_date": min(parsed_dates).date().isoformat() if parsed_dates else None,
        },
        "top_employers": top_employers,
        "salary": salary_summary,
        "confidence": confidence,
        "confidence_thresholds": CONFIDENCE_THRESHOLDS_DOC,
    }


def merge_batch_results(
    batches: list[BatchAnalysisResult],
    total_postings: int,
) -> dict[str, Any]:
    """Merge per-batch skill extractions, guaranteeing each skill counts once per posting."""
    per_posting_skills: dict[str, set[str]] = {}
    themes: list[str] = []
    seen_themes: set[str] = set()

    for batch in batches:
        for entry in batch.postings:
            pid = str(entry.posting_id).strip()
            if not pid:
                continue
            skill_set = per_posting_skills.setdefault(pid, set())
            for raw_skill in entry.skills:
                canonical = normalize_skill_name(raw_skill)
                if canonical:
                    skill_set.add(canonical)

        for theme in batch.key_themes:
            cleaned_theme = re.sub(r"\s+", " ", str(theme or "").strip())
            if cleaned_theme and cleaned_theme.lower() not in seen_themes:
                seen_themes.add(cleaned_theme.lower())
                themes.append(cleaned_theme)

    skill_counter: Counter[str] = Counter()
    for skills in per_posting_skills.values():
        for skill in skills:
            skill_counter[skill] += 1

    denom = max(total_postings, len(per_posting_skills), 1)
    top_skills = [
        {
            "skill": skill,
            "count": count,
            "share_pct": round((count / denom) * 100.0, 1),
        }
        for skill, count in sorted(skill_counter.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    ]

    return {
        "postings_with_skills": len(per_posting_skills),
        "top_skills": top_skills,
        "key_themes": themes,
    }


def analyse_postings_in_batches(
    postings: list[dict[str, Any]],
    *,
    role: str,
    location: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Split postings into batches, extract skills via structured LLM output, and merge in Python."""
    if not postings:
        return {
            "batch_size": batch_size,
            "batches_processed": 0,
            "raw_batches": [],
            "postings_with_skills": 0,
            "top_skills": [],
            "key_themes": [],
        }

    size = max(1, int(batch_size))
    chunks = [postings[i : i + size] for i in range(0, len(postings), size)]
    llm = get_llm(temperature=0.0).with_structured_output(BatchAnalysisResult)

    batch_results: list[BatchAnalysisResult] = []
    for idx, chunk in enumerate(chunks):
        compact_lines: list[str] = []
        for pos, job in enumerate(chunk):
            pid = str(job.get("id") or f"batch{idx}_item{pos}").strip()
            title = str(job.get("title", "")).strip()
            company = str(job.get("company", "")).strip()
            desc = re.sub(r"\s+", " ", str(job.get("description", "")).strip())[:350]
            compact_lines.append(f"- posting_id={pid} | title={title} | company={company} | snippet={desc}")

        messages = [
            SystemMessage(
                content=(
                    "You extract specific technical tools, languages, platforms, and core skills from job postings. "
                    "For every posting_id in the batch, return canonical skill names "
                    "(merge variants such as Postgres->PostgreSQL, JS->JavaScript, k8s->Kubernetes, "
                    "MS Excel->Excel, PowerBI->Power BI, AI->Artificial Intelligence). "
                    "Prefer concrete skills/tools (e.g. SQL, Python, Power BI, Tableau, Excel) over vague nouns. "
                    "List each skill at most once per posting_id and only include skills present in the text. "
                    "Also summarize 1-3 brief qualitative themes for the batch."
                )
            ),
            HumanMessage(
                content=(
                    f"Target role: {role} | Location: {location}\n"
                    f"Batch {idx + 1} of {len(chunks)}:\n" + "\n".join(compact_lines)
                )
            ),
        ]

        result: BatchAnalysisResult = invoke_with_retry(llm, messages, sleep_fn=sleep_fn)
        batch_results.append(result)

        if idx < len(chunks) - 1 and batch_delay > 0:
            sleep_fn(batch_delay)

    merged = merge_batch_results(batch_results, total_postings=len(postings))
    return {
        "batch_size": size,
        "batches_processed": len(chunks),
        "raw_batches": [b.model_dump() for b in batch_results],
        **merged,
    }
