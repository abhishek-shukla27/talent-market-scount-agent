"""Deterministic market statistics and batched LLM skill & relevance extraction."""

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

# Clear, documented thresholds computed strictly in Python from sample size AND consistency.
HIGH_CONFIDENCE_MIN = 25
MEDIUM_CONFIDENCE_MIN = 10
CONFIDENCE_THRESHOLDS_DOC = (
    f"Sample size: High >= {HIGH_CONFIDENCE_MIN}, Medium {MEDIUM_CONFIDENCE_MIN}-{HIGH_CONFIDENCE_MIN - 1}, "
    f"Low < {MEDIUM_CONFIDENCE_MIN} relevant postings; downgraded one level when evidence is inconsistent "
    "(wide pay spread IQR/median > 0.60, mixed pay periods, top-skill consensus < 20%, "
    "> 30% missing dates/employers, or > 35% irrelevant postings filtered)."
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
    "large language models": "LLMs",
    "large language model": "LLMs",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "rag": "Retrieval Augmented Generation",
    "retrieval augmented generation": "Retrieval Augmented Generation",
    "retrieval-augmented generation": "Retrieval Augmented Generation",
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
    """Relevance judgment and skills extracted from a single posting in a batch."""

    posting_id: str = Field(description="The exact posting_id provided in the prompt.")
    is_relevant: bool = Field(
        default=True,
        description=(
            "True if this posting genuinely matches or closely relates to the target role; "
            "False if it is off-topic or for a different profession."
        ),
    )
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
    """Assign base High / Medium / Low confidence from supporting posting count."""
    if supporting_count >= HIGH_CONFIDENCE_MIN:
        return "High"
    if supporting_count >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


def _downgrade_confidence(level: ConfidenceLevel) -> ConfidenceLevel:
    """Step confidence down one tier when evidence consistency is weak/mixed."""
    if level == "High":
        return "Medium"
    if level == "Medium":
        return "Low"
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


def _posting_key(job: dict[str, Any], index: int) -> str:
    """Stable identifier used to correlate batch LLM outputs back to posting dicts."""
    pid = str(job.get("id", "")).strip()
    return pid if pid else f"item_{index}"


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
    """Compute representative annual pay for one non-predicted posting."""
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

    hourly_hint = any(tok in desc for tok in ("per hour", "/hr", "/hour", "an hour", "hourly"))
    monthly_hint = any(tok in desc for tok in ("per month", "/month", "/mo", "a month", "monthly"))

    if (currency != "INR" and mid < 200) or (hourly_hint and mid < 500):
        return mid * 2080.0, "hourly"
    if monthly_hint and ((currency == "INR" and mid < 500000) or (currency != "INR" and mid < 20000)):
        return mid * 12.0, "monthly"
    return mid, None


def compute_insight_confidences(
    *,
    total_postings: int,
    fetched_count: int,
    irrelevant_removed_count: int,
    posted_last_30_days: int,
    undated_count: int,
    named_employer_postings: int,
    salary_summary: dict[str, Any],
    hourly_converted: int,
    monthly_converted: int,
    top_skills: list[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Assign confidence tags & reasons using BOTH sample size and consistency."""
    # 1. Demand & Volume
    demand_level = compute_confidence(total_postings)
    demand_reasons = [f"n={total_postings}"]
    if total_postings > 0:
        recent_share = posted_last_30_days / total_postings
        undated_share = undated_count / total_postings
        noise_share = irrelevant_removed_count / fetched_count if fetched_count > 0 else 0.0
        if recent_share < 0.5 or undated_share > 0.3 or noise_share > 0.35:
            demand_level = _downgrade_confidence(demand_level)
            demand_reasons.append("downgraded for mixed recency/dates or high noise filtered")
        else:
            demand_reasons.append("consistent recent timestamps")

    # 2. Compensation
    disclosed = int(salary_summary.get("disclosed_count", 0))
    comp_level = compute_confidence(disclosed)
    comp_reasons = [f"n={disclosed} non-predicted"]
    if disclosed >= 3:
        median = salary_summary.get("median") or 0
        q1 = salary_summary.get("q1")
        q3 = salary_summary.get("q3")
        iqr_ratio = ((q3 - q1) / median) if (median and q1 is not None and q3 is not None) else 0.0
        mixed_periods = (hourly_converted + monthly_converted) > 0
        if iqr_ratio > 0.6 or mixed_periods:
            comp_level = _downgrade_confidence(comp_level)
            comp_reasons.append(f"mixed pay signals (IQR/median={iqr_ratio:.2f})")
        else:
            comp_reasons.append(f"tight pay spread (IQR/median={iqr_ratio:.2f})")
    elif disclosed > 0:
        comp_reasons.append("directional sample (< 10 disclosures)")

    # 3. Skills
    skills_level = compute_confidence(total_postings)
    skills_reasons = [f"n={total_postings}"]
    if total_postings > 0:
        top_share = float(top_skills[0]["share_pct"]) if top_skills else 0.0
        if top_share < 20.0:
            skills_level = _downgrade_confidence(skills_level)
            skills_reasons.append(f"fragmented skills (top skill {top_share:.0f}% < 20%)")
        else:
            skills_reasons.append(f"clear top-skill consensus ({top_share:.0f}%)")

    # 4. Top Employers
    emp_level = compute_confidence(total_postings)
    emp_reasons = [f"n={total_postings}"]
    if total_postings > 0:
        named_share = named_employer_postings / total_postings
        if named_share < 0.7:
            emp_level = _downgrade_confidence(emp_level)
            emp_reasons.append(f"missing employer names ({named_share:.0%} named)")
        else:
            emp_reasons.append(f"{named_share:.0%} postings name an employer")

    return {
        "demand": {"level": demand_level, "reason": "; ".join(demand_reasons)},
        "compensation": {"level": comp_level, "reason": "; ".join(comp_reasons)},
        "skills": {"level": skills_level, "reason": "; ".join(skills_reasons)},
        "employers": {"level": emp_level, "reason": "; ".join(emp_reasons)},
    }


def compute_market_stats(
    postings: list[dict[str, Any]],
    *,
    country_code: str = "us",
    preferred_currency: Optional[str] = None,
    now: Optional[datetime] = None,
    top_skills: Optional[list[dict[str, Any]]] = None,
    adzuna_total_count: Optional[int] = None,
    fetched_count: Optional[int] = None,
    irrelevant_removed_count: int = 0,
) -> dict[str, Any]:
    """Compute demand, recency, top employers, salary quartiles, and consistency-aware confidence."""
    total_postings = len(postings)
    total_fetched = fetched_count if fetched_count is not None else total_postings
    ref_now = now or datetime.now(timezone.utc)

    inferred_country = next(
        (str(p.get("country", "")).strip().lower() for p in postings if p.get("country")),
        country_code.strip().lower(),
    )
    currency = COUNTRY_CURRENCY_MAP.get(inferred_country, (preferred_currency or "USD").upper())

    last_7 = 0
    last_14 = 0
    last_30 = 0
    undated = 0
    parsed_dates: list[datetime] = []
    employer_counter: Counter[str] = Counter()
    named_employer_postings = 0

    for p in postings:
        company = str(p.get("company", "")).strip()
        if company and company.lower() not in {"unknown", "confidential", "n/a"}:
            employer_counter[company] += 1
            named_employer_postings += 1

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
        salary_summary = {
            "status": "none",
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
            "notes": salary_notes + ["No non-predicted salary data disclosed in the analysed postings."],
        }
    elif disclosed_count < 3:
        salary_summary = {
            "status": "insufficient",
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
                f"Directional only: {disclosed_count} non-predicted salary posting(s); "
                "quartiles cannot be computed reliably."
            ],
        }
    else:
        quartiles = statistics.quantiles(annual_salaries, n=4, method="inclusive")
        directional_note = (
            [f"Directional only: fewer than 10 postings ({disclosed_count}) disclose non-predicted pay."]
            if disclosed_count < 10
            else []
        )
        salary_summary = {
            "status": "ok",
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
            "notes": salary_notes + directional_note,
        }

    skills_list = top_skills or []
    conf_details = compute_insight_confidences(
        total_postings=total_postings,
        fetched_count=total_fetched,
        irrelevant_removed_count=irrelevant_removed_count,
        posted_last_30_days=last_30,
        undated_count=undated,
        named_employer_postings=named_employer_postings,
        salary_summary=salary_summary,
        hourly_converted=hourly_converted,
        monthly_converted=monthly_converted,
        top_skills=skills_list,
    )

    confidence = {k: v["level"] for k, v in conf_details.items()}

    # Structured signals for hiring outlook so rating weighs demand vs inferred supply & pay.
    iqr_spread = None
    if salary_summary["median"] and salary_summary["q1"] is not None and salary_summary["q3"] is not None:
        iqr_spread = round((salary_summary["q3"] - salary_summary["q1"]) / salary_summary["median"], 2)

    outlook_signals = {
        "adzuna_total_count": adzuna_total_count,
        "postings_analysed": total_postings,
        "unique_named_employers": len(employer_counter),
        "posted_last_7_days": last_7,
        "salary_disclosed_share_pct": disclosed_share_pct,
        "salary_iqr_to_median_ratio": iqr_spread,
        "supply_measurement": "Talent supply is not measured directly from job listings; inferred from demand, employer competition, skill specialization, and pay signals.",
    }

    return {
        "country_code": inferred_country,
        "adzuna_total_count": adzuna_total_count,
        "postings_fetched": total_fetched,
        "irrelevant_removed_count": irrelevant_removed_count,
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
        "confidence_details": conf_details,
        "confidence_thresholds": CONFIDENCE_THRESHOLDS_DOC,
        "outlook_signals": outlook_signals,
    }


def merge_batch_results(
    batches: list[BatchAnalysisResult],
    total_postings: int,
    *,
    excluded_ids: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Merge per-batch skill extractions for relevant postings, counting each skill once per posting."""
    excluded = excluded_ids or set()
    per_posting_skills: dict[str, set[str]] = {}
    themes: list[str] = []
    seen_themes: set[str] = set()

    for batch in batches:
        for entry in batch.postings:
            pid = str(entry.posting_id).strip()
            if not pid or pid in excluded or not entry.is_relevant:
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


def filter_relevant_postings(
    postings: list[dict[str, Any]],
    irrelevant_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split postings into (relevant, removed) using posting IDs flagged as off-topic."""
    relevant: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for idx, job in enumerate(postings):
        pid = _posting_key(job, idx)
        if pid in irrelevant_ids:
            removed.append(job)
        else:
            relevant.append(job)
    return relevant, removed


def analyse_postings_in_batches(
    postings: list[dict[str, Any]],
    *,
    role: str,
    location: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Split postings into batches, filter relevance & extract skills via LLM, and merge in Python."""
    if not postings:
        return {
            "batch_size": batch_size,
            "batches_processed": 0,
            "raw_batches": [],
            "irrelevant_ids": [],
            "relevant_count": 0,
            "postings_with_skills": 0,
            "top_skills": [],
            "key_themes": [],
        }

    size = max(1, int(batch_size))
    indexed_postings = [(_posting_key(job, idx), job) for idx, job in enumerate(postings)]
    chunks = [indexed_postings[i : i + size] for i in range(0, len(indexed_postings), size)]
    llm = get_llm(temperature=0.0).with_structured_output(BatchAnalysisResult)

    batch_results: list[BatchAnalysisResult] = []
    for idx, chunk in enumerate(chunks):
        compact_lines: list[str] = []
        for pid, job in chunk:
            title = str(job.get("title", "")).strip()
            company = str(job.get("company", "")).strip()
            desc = re.sub(r"\s+", " ", str(job.get("description", "")).strip())[:350]
            compact_lines.append(f"- posting_id={pid} | title={title} | company={company} | snippet={desc}")

        messages = [
            SystemMessage(
                content=(
                    "You evaluate job postings for relevance and extract technical/domain skills. "
                    "For every posting_id in the batch:\n"
                    "1. Set is_relevant=True if the job matches or closely relates to the target role; "
                    "set is_relevant=False if it is clearly an unrelated profession/discipline.\n"
                    "2. Extract canonical skill names (merge variants such as Postgres->PostgreSQL, "
                    "JS->JavaScript, k8s->Kubernetes, MS Excel->Excel, PowerBI->Power BI, "
                    "AI->Artificial Intelligence, LLM->LLMs, RAG->Retrieval Augmented Generation). "
                    "Prefer concrete skills/tools over vague nouns, list each skill once per posting_id, "
                    "and only include skills present in the text.\n"
                    "3. Summarize 1-3 brief qualitative themes for the batch."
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

    irrelevant_ids = {
        str(entry.posting_id).strip()
        for batch in batch_results
        for entry in batch.postings
        if not entry.is_relevant and str(entry.posting_id).strip()
    }
    relevant_count = max(0, len(postings) - len(irrelevant_ids))
    merged = merge_batch_results(
        batch_results,
        total_postings=relevant_count,
        excluded_ids=irrelevant_ids,
    )
    return {
        "batch_size": size,
        "batches_processed": len(chunks),
        "raw_batches": [b.model_dump() for b in batch_results],
        "irrelevant_ids": sorted(irrelevant_ids),
        "relevant_count": relevant_count,
        **merged,
    }
