"""Phase 2 tests: Adzuna @tool errors, secret safety, dedupe, and broaden loop (max 2)."""

from types import SimpleNamespace
from unittest.mock import patch

import requests
from langgraph.checkpoint.memory import MemorySaver

from scout_agent.analysis import BatchAnalysisResult
from scout_agent.graph import build_graph
from scout_agent.nodes import ClarityAssessment, LLMBriefNarrative
from scout_agent.tools import search_adzuna_jobs


def _make_job(job_id: str, title: str = "ML Engineer") -> dict:
    return {
        "id": job_id,
        "title": title,
        "company": {"display_name": f"Company {job_id}"},
        "location": {"display_name": "Austin, TX"},
        "salary_min": 120000,
        "salary_max": 150000,
        "salary_is_predicted": "0",
        "created": "2026-12-10T00:00:00Z",
        "redirect_url": f"https://example.com/jobs/{job_id}",
        "description": "Python and SQL required.",
    }


def test_adzuna_tool_handles_timeout_rate_limit_and_bad_keys_without_leaking():
    secret_id = "super-secret-id-123"
    secret_key = "super-secret-key-999"

    with patch.dict("os.environ", {"ADZUNA_APP_ID": secret_id, "ADZUNA_APP_KEY": secret_key}):
        with patch("scout_agent.tools.requests.get", side_effect=requests.Timeout("timed out")):
            res_timeout = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
        assert res_timeout["ok"] is False
        assert "timed out" in res_timeout["error"].lower()
        assert secret_id not in str(res_timeout)
        assert secret_key not in str(res_timeout)

        with patch("scout_agent.tools.requests.get", return_value=SimpleNamespace(status_code=429)):
            res_429 = search_adzuna_jobs.invoke({"what": "Data Analyst"})
        assert res_429["ok"] is False
        assert "429" in res_429["error"]
        assert secret_id not in str(res_429)
        assert secret_key not in str(res_429)

        with patch("scout_agent.tools.requests.get", return_value=SimpleNamespace(status_code=401)):
            res_401 = search_adzuna_jobs.invoke({"what": "Data Analyst"})
        assert res_401["ok"] is False
        assert "401" in res_401["error"]
        assert secret_id not in str(res_401)
        assert secret_key not in str(res_401)


def test_adzuna_tool_handles_missing_credentials():
    with (
        patch("scout_agent.tools.load_dotenv"),
        patch.dict("os.environ", {"ADZUNA_APP_ID": "", "ADZUNA_APP_KEY": ""}, clear=False),
    ):
        res = search_adzuna_jobs.invoke({"what": "Data Analyst"})
    assert res["ok"] is False
    assert "missing" in res["error"].lower()


def test_dedupe_and_broaden_loop_stops_after_max_two_retries():
    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _messages):
            if self._schema is ClarityAssessment:
                return ClarityAssessment(role="Rust Compiler Engineer", location="Boise", is_clear=True, questions=[])
            if self._schema is BatchAnalysisResult:
                return BatchAnalysisResult(postings=[], key_themes=["Niche systems demand"])
            return LLMBriefNarrative(
                summary="Niche market with limited postings.",
                demand_finding="Few postings found even after broadening.",
                compensation_finding="Limited non-predicted salary data.",
                skills_finding="Rust and systems skills requested.",
                employer_finding="Small set of hiring employers.",
                suggested_job_title="Rust Compiler Engineer",
                hiring_outlook_rating="Hard to fill",
                hiring_outlook_reason="Small candidate and posting pool in local market.",
            )

    class _FakeBound:
        def invoke(self, _messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Rust Compiler Engineer", "where": "Boise", "country": "us"},
                    }
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def bind_tools(self, _tools):
            return _FakeBound()

    # Attempt 1 returns 5 jobs; Attempt 2 returns 3 overlapping + 2 new (total 7); Attempt 3 returns 3 new (total 10).
    # Total is still < 20, so retry_count must hit 2 and stop broadening.
    responses = [
        SimpleNamespace(status_code=200, json=lambda: {"count": 5, "results": [_make_job(str(i)) for i in range(1, 6)]}),
        SimpleNamespace(status_code=200, json=lambda: {"count": 5, "results": [_make_job(str(i)) for i in range(3, 8)]}),
        SimpleNamespace(status_code=200, json=lambda: {"count": 3, "results": [_make_job(str(i)) for i in range(8, 11)]}),
    ]

    with (
        patch("scout_agent.nodes.get_llm", return_value=_FakeLLM()),
        patch("scout_agent.analysis.get_llm", return_value=_FakeLLM()),
        patch("scout_agent.tools.requests.get", side_effect=responses),
        patch.dict("os.environ", {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        graph = build_graph(MemorySaver())
        result = graph.invoke(
            {"raw_request": "Rust Compiler Engineer, Boise"},
            config={"configurable": {"thread_id": "test-broaden-max2"}},
        )

    assert result["retry_count"] == 2
    assert len(result["fetch_attempts"]) == 3
    assert len(result["postings"]) == 10
    assert result["fetch_attempts"][0]["new_unique"] == 5
    assert result["fetch_attempts"][1]["raw_returned"] == 5
    assert result["fetch_attempts"][1]["new_unique"] == 2
    assert result["fetch_attempts"][2]["total_unique"] == 10
    assert any("2 broaden retries" in a for a in result["assumptions"])
