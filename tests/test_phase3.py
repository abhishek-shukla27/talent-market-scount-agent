"""Phase 3 tests: batched analysis, skill normalization, Python stats, confidence, Pydantic brief, retries."""

from datetime import datetime, timezone
from unittest.mock import patch

from scout_agent.analysis import (
    BatchAnalysisResult,
    PostingSkills,
    analyse_postings_in_batches,
    compute_confidence,
    compute_market_stats,
    merge_batch_results,
    normalize_skill_name,
)
from scout_agent.brief import MarketBrief
from scout_agent.llm import invoke_with_retry
from scout_agent.nodes import (
    LLMBriefNarrative,
    _format_salary_band,
    analyse_batches_node,
    write_brief_node,
)


def _posting(
    pid: str,
    *,
    company: str = "Acme Corp",
    country: str = "us",
    salary_min=None,
    salary_max=None,
    predicted: bool = False,
    created: str = "2026-12-10T10:00:00Z",
    description: str = "SQL and Python required.",
) -> dict:
    return {
        "id": pid,
        "title": f"Data Analyst {pid}",
        "company": company,
        "location": "Austin, TX",
        "country": country,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": predicted,
        "created": created,
        "description": description,
    }


def test_skill_variant_merging_and_once_per_posting_counting():
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("postgresql") == "PostgreSQL"
    assert normalize_skill_name("js") == "JavaScript"
    assert normalize_skill_name("k8s") == "Kubernetes"
    assert normalize_skill_name("PowerBI") == "Power BI"

    batches = [
        BatchAnalysisResult(
            postings=[
                PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "JS", "SQL"]),
                PostingSkills(posting_id="2", skills=["postgres", "JavaScript", "k8s"]),
            ],
            key_themes=["Database and JS demand"],
        )
    ]

    merged = merge_batch_results(batches, total_postings=2)
    counts = {item["skill"]: item["count"] for item in merged["top_skills"]}

    # Posting 1 listed both 'Postgres' and 'PostgreSQL', yet PostgreSQL must only count once per posting.
    assert counts["PostgreSQL"] == 2
    assert counts["JavaScript"] == 2
    assert counts["SQL"] == 1
    assert counts["Kubernetes"] == 1


def test_small_batch_analysis_splits_and_merges():
    postings = [_posting(str(i)) for i in range(1, 8)]  # 7 postings -> batches of 3 -> 3 calls (3, 3, 1)
    call_batches: list[str] = []

    class _FakeBatchStructured:
        def invoke(self, messages):
            human_text = messages[1].content
            call_batches.append(human_text)
            pids = [
                line.split("posting_id=")[1].split(" |")[0]
                for line in human_text.splitlines()
                if "posting_id=" in line
            ]
            return BatchAnalysisResult(
                postings=[PostingSkills(posting_id=pid, skills=["SQL", "Python"]) for pid in pids],
                key_themes=[f"Theme from batch {len(call_batches)}"],
            )

    class _FakeLLM:
        def with_structured_output(self, _schema):
            return _FakeBatchStructured()

    sleep_calls: list[float] = []
    with patch("scout_agent.analysis.get_llm", return_value=_FakeLLM()):
        result = analyse_postings_in_batches(
            postings,
            role="Data Analyst",
            location="Austin",
            batch_size=3,
            batch_delay=0.5,
            sleep_fn=sleep_calls.append,
        )

    assert result["batches_processed"] == 3
    assert result["batch_size"] == 3
    assert len(call_batches) == 3
    assert len(sleep_calls) == 2  # slept between batch 1->2 and 2->3
    counts = {item["skill"]: item["count"] for item in result["top_skills"]}
    assert counts == {"Python": 7, "SQL": 7}


def test_salary_stats_exclude_predicted_and_compute_quartiles_and_employers():
    now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    postings = [
        _posting("1", company="Alpha", salary_min=80000, salary_max=100000, predicted=False, created="2026-12-11T00:00:00Z"),   # 90k
        _posting("2", company="Alpha", salary_min=100000, salary_max=120000, predicted=False, created="2026-12-09T00:00:00Z"), # 110k
        _posting("3", company="Beta", salary_min=120000, salary_max=140000, predicted=False, created="2026-12-01T00:00:00Z"),  # 130k
        _posting("4", company="Gamma", salary_min=50, salary_max=50, predicted=False, description="Pays $50 per hour"),          # 50 * 2080 = 104k
        # Predicted salary MUST be excluded from pay stats even though numbers are present:
        _posting("5", company="Alpha", salary_min=999999, salary_max=999999, predicted=True),
        _posting("6", company="Delta", salary_min=None, salary_max=None, predicted=False),
    ]

    stats = compute_market_stats(postings, country_code="us", now=now)

    assert stats["total_postings"] == 6
    assert stats["top_employers"][0] == {"company": "Alpha", "count": 3}
    assert stats["recency"]["posted_last_7_days"] == 5
    assert stats["recency"]["posted_last_14_days"] == 6

    sal = stats["salary"]
    assert sal["currency"] == "USD"
    assert sal["period"] == "annual"
    assert sal["status"] == "ok"
    assert sal["disclosed_count"] == 4
    assert sal["predicted_excluded_count"] == 1
    assert sal["disclosed_share_pct"] == 66.7
    assert sal["min"] == 90000
    assert sal["max"] == 130000
    # Sorted values: [90000, 104000, 110000, 130000] -> median = 107000
    assert sal["median"] == 107000
    assert sal["q1"] is not None and sal["q3"] is not None
    assert sal["q1"] <= sal["median"] <= sal["q3"]


def test_little_or_no_salary_data_never_invents_numbers():
    # Only predicted salaries -> real disclosed_count must be 0 ("none")
    only_predicted = [
        _posting("1", country="in", salary_min=100000, salary_max=120000, predicted=True),
        _posting("2", country="in", salary_min=None, salary_max=None, predicted=False),
    ]
    stats_none = compute_market_stats(only_predicted, country_code="in")
    assert stats_none["salary"]["currency"] == "INR"
    assert stats_none["salary"]["status"] == "none"
    assert stats_none["salary"]["disclosed_count"] == 0
    assert stats_none["salary"]["predicted_excluded_count"] == 1
    assert stats_none["salary"]["median"] is None
    assert "No non-predicted INR salary data" in _format_salary_band(stats_none["salary"])

    # Only 2 non-predicted salaries -> "insufficient" (no quartiles invented, directional)
    two_real = [
        _posting("1", country="in", salary_min=800000, salary_max=1000000, predicted=False),
        _posting("2", country="in", salary_min=1200000, salary_max=1400000, predicted=False),
    ]
    stats_few = compute_market_stats(two_real, country_code="in")
    assert stats_few["salary"]["status"] == "insufficient"
    assert stats_few["salary"]["q1"] is None
    assert stats_few["salary"]["q3"] is None
    assert "Directional only" in _format_salary_band(stats_few["salary"])

    # 5 non-predicted salaries (< 10) -> quartiles computed, but still labeled directional
    five_real = [
        _posting(str(i), country="in", salary_min=800000 + i * 100000, salary_max=1000000 + i * 100000, predicted=False)
        for i in range(5)
    ]
    stats_five = compute_market_stats(five_real, country_code="in")
    assert stats_five["salary"]["status"] == "ok"
    assert stats_five["salary"]["disclosed_count"] == 5
    assert _format_salary_band(stats_five["salary"]).startswith("Directional only (5 postings):")


def test_confidence_thresholds_and_pydantic_brief_json_and_markdown():
    assert compute_confidence(5) == "Low"
    assert compute_confidence(10) == "Medium"
    assert compute_confidence(24) == "Medium"
    assert compute_confidence(25) == "High"

    # 26 postings total (High demand/skills/employers) but only 2 disclosed salaries (Low compensation)
    postings = [
        _posting(
            str(i),
            company=f"Employer {i % 4}",
            country="in",
            salary_min=900000 if i < 2 else None,
            salary_max=1100000 if i < 2 else None,
            predicted=(i >= 2 and i < 5),
        )
        for i in range(26)
    ]

    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, messages):
            if self._schema is BatchAnalysisResult:
                human_text = messages[1].content
                pids = [
                    line.split("posting_id=")[1].split(" |")[0]
                    for line in human_text.splitlines()
                    if "posting_id=" in line
                ]
                return BatchAnalysisResult(
                    postings=[PostingSkills(posting_id=pid, skills=["SQL", "PowerBI"]) for pid in pids],
                    key_themes=["BI reporting heavy"],
                )
            return LLMBriefNarrative(
                summary="Active hiring for Data Analysts in Bangalore across 26 postings.",
                demand_finding="26 recent postings found across multiple employers.",
                compensation_finding="Only 2 non-predicted salary disclosures; pay evidence is insufficient.",
                skills_finding="SQL and Power BI lead skill requirements.",
                employer_finding="Employer 0 and Employer 1 lead hiring volume.",
                suggested_job_title="Data Analyst",
                hiring_outlook_rating="Competitive",
                hiring_outlook_reason="Steady demand across 26 active listings.",
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

    state = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "search_plan": {"country_code": "in", "days_back": 30},
        "postings": postings,
        "adzuna_total_count": 211,
        "clarifying_questions": [],
        "clarification_completed": False,
        "api_errors": [],
        "assumptions": [],
        "retry_count": 0,
    }

    with (
        patch("scout_agent.analysis.get_llm", return_value=_FakeLLM()),
        patch("scout_agent.nodes.get_llm", return_value=_FakeLLM()),
        patch.dict("os.environ", {"ANALYSIS_BATCH_SIZE": "10", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        state.update(analyse_batches_node(state))
        state.update(write_brief_node(state))

    brief = MarketBrief.model_validate(state["brief_json"])
    assert brief.run_notes.adzuna_total_count == 211
    assert brief.run_notes.postings_analysed == 26
    assert brief.run_notes.non_predicted_salary_postings == 2
    assert brief.run_notes.predicted_salaries_excluded == 3
    assert brief.recommendations.top_skills == ["Power BI", "SQL"]
    assert [s.posting_count for s in brief.recommendations.top_skills_with_counts] == [26, 26]
    assert "Directional only" in brief.recommendations.salary_band
    assert any("Currency:" in a for a in brief.run_notes.assumptions)
    assert any("Annual pay:" in a for a in brief.run_notes.assumptions)
    assert any("Date range:" in a for a in brief.run_notes.assumptions)
    assert any("Fetch limit:" in a for a in brief.run_notes.assumptions)

    conf_by_cat = {ins.category: (ins.confidence, ins.posting_count) for ins in brief.insights}
    assert conf_by_cat["Demand & Volume"] == ("High", 26)
    assert conf_by_cat["Compensation"] == ("Low", 2)
    assert conf_by_cat["Skills"] == ("High", 26)

    md = state["brief_markdown"]
    assert "**Adzuna Total Matching Listings (`count`)**: 211" in md
    assert "Power BI (26/26 postings)" in md
    for heading in ("## Summary", "## Insights", "## Recommendations", "## Hiring Outlook", "## Run Notes"):
        assert heading in md


def test_irrelevant_postings_removed_and_consistency_downgrades_confidence():
    # 30 postings: 4 irrelevant (marked is_relevant=False), 26 relevant but with >30% missing companies
    # and wide pay dispersion (IQR/median > 0.60) -> Employers & Compensation downgrade for inconsistency.
    postings = [
        _posting(
            str(i),
            company="" if i < 12 else f"Employer {i % 5}",
            country="us",
            salary_min=40000 if i % 2 == 0 else 180000,
            salary_max=50000 if i % 2 == 0 else 200000,
            predicted=False,
        )
        for i in range(30)
    ]

    class _FakeStructured:
        def invoke(self, messages):
            human_text = messages[1].content
            pids = [
                line.split("posting_id=")[1].split(" |")[0]
                for line in human_text.splitlines()
                if "posting_id=" in line
            ]
            return BatchAnalysisResult(
                postings=[
                    PostingSkills(
                        posting_id=pid,
                        is_relevant=(int(pid) >= 4),
                        skills=["Python"] if int(pid) >= 4 else ["Sales"],
                    )
                    for pid in pids
                ],
                key_themes=["Mixed seniority"],
            )

    class _FakeLLM:
        def with_structured_output(self, _schema):
            return _FakeStructured()

    state = {
        "role": "Data Engineer",
        "location": "Austin",
        "search_plan": {"country_code": "us", "days_back": 30},
        "postings": postings,
        "adzuna_total_count": 120,
        "assumptions": [],
    }
    with (
        patch("scout_agent.analysis.get_llm", return_value=_FakeLLM()),
        patch.dict("os.environ", {"ANALYSIS_BATCH_SIZE": "15", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        updated = analyse_batches_node(state)

    stats = updated["computed_stats"]
    assert stats["postings_fetched"] == 30
    assert stats["irrelevant_removed_count"] == 4
    assert stats["total_postings"] == 26
    # 'Sales' from irrelevant postings must be excluded.
    skill_names = {s["skill"] for s in stats["top_skills"]}
    assert "Sales" not in skill_names
    assert stats["top_skills"] == [{"skill": "Python", "count": 26, "share_pct": 100.0}]
    # 26 relevant postings (>=25) would normally be High, but wide pay spread & missing companies downgrade to Medium.
    assert stats["confidence"]["compensation"] == "Medium"
    assert stats["confidence"]["employers"] == "Medium"
    assert stats["confidence"]["demand"] == "High"


def test_invoke_with_retry_waits_on_rate_limit():
    class RateLimitError(Exception):
        pass

    attempts = {"n": 0}

    class _FlakyRunnable:
        def invoke(self, _messages):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RateLimitError("Error code: 429 - Rate limit reached. Please try again in 1.5s.")
            return "ok"

    waits: list[float] = []
    res = invoke_with_retry(_FlakyRunnable(), ["hello"], max_retries=3, sleep_fn=waits.append)

    assert res == "ok"
    assert attempts["n"] == 3
    assert len(waits) == 2
    assert waits[0] == 2.0  # 1.5s + 0.5s buffer
