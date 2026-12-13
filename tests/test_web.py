"""Web UI API tests: FastAPI /start, /resume, shared MemorySaver state, and safe errors."""

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as web_app
from scout_agent.analysis import BatchAnalysisResult
from scout_agent.nodes import (
    ClarificationMerge,
    ClarityAssessment,
    LLMBriefNarrative,
)


def _fake_llm(clear: bool):
    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _messages):
            if self._schema is ClarityAssessment:
                if clear:
                    return ClarityAssessment(role="Data Analyst", location="Bangalore", is_clear=True, questions=[])
                return ClarityAssessment(
                    role="Engineer",
                    location="Texas",
                    is_clear=False,
                    questions=["Which engineering track?", "Which Texas city?"],
                )
            if self._schema is ClarificationMerge:
                return ClarificationMerge(role="Software Engineer", location="Austin, TX", is_vague=False)
            if self._schema is BatchAnalysisResult:
                return BatchAnalysisResult(postings=[], key_themes=["Active demand"])
            return LLMBriefNarrative(
                summary="Active market across 20 postings.",
                demand_finding="20 active postings found.",
                compensation_finding="No non-predicted salary data disclosed.",
                skills_finding="Python and SQL lead.",
                employer_finding="Multiple employers hiring.",
                suggested_job_title="Software Engineer" if not clear else "Data Analyst",
                hiring_outlook_rating="Competitive",
                hiring_outlook_reason="Steady demand across local employers.",
            )

    class _FakeBound:
        def invoke(self, _messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
                    }
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def bind_tools(self, _tools):
            return _FakeBound()

    return _FakeLLM()


def test_index_serves_html():
    client = TestClient(web_app.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Talent Market Scout" in resp.text
    assert "https://cdn.tailwindcss.com" in resp.text


def test_start_clear_request_returns_brief():
    client = TestClient(web_app.app)
    jobs = [
        {"id": str(i), "title": "Data Analyst", "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"}}
        for i in range(20)
    ]
    fake = _fake_llm(clear=True)

    with (
        patch("scout_agent.nodes.get_llm", return_value=fake),
        patch("scout_agent.analysis.get_llm", return_value=fake),
        patch("scout_agent.tools.requests.get", return_value=SimpleNamespace(status_code=200, json=lambda: {"count": 20, "results": jobs})),
        patch.dict("os.environ", {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        resp = client.post("/start", json={"request": "Data Analyst, Bangalore"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["thread_id"]
    assert data["brief_json"]["role"] == "Data Analyst"
    assert "## Summary" in data["brief_markdown"]


def test_start_ambiguous_pauses_and_resume_continues_same_thread():
    client = TestClient(web_app.app)
    jobs = [
        {"id": str(i), "title": "Software Engineer", "company": {"display_name": "Beta"}, "location": {"display_name": "Austin, TX"}}
        for i in range(20)
    ]
    fake = _fake_llm(clear=False)

    with (
        patch("scout_agent.nodes.get_llm", return_value=fake),
        patch("scout_agent.analysis.get_llm", return_value=fake),
        patch("scout_agent.tools.requests.get", return_value=SimpleNamespace(status_code=200, json=lambda: {"count": 20, "results": jobs})),
        patch.dict("os.environ", {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        start_resp = client.post("/start", json={"request": "Engineer, Texas"})
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["status"] == "needs_clarification"
        assert len(start_data["questions"]) == 2
        thread_id = start_data["thread_id"]

        resume_resp = client.post(
            "/resume",
            json={"thread_id": thread_id, "answers": ["Software Engineer", "Austin, TX"]},
        )

    assert resume_resp.status_code == 200
    resume_data = resume_resp.json()
    assert resume_data["status"] == "completed"
    assert resume_data["thread_id"] == thread_id
    assert resume_data["brief_json"]["role"] == "Software Engineer"
    assert resume_data["brief_json"]["location"] == "Austin, TX"


def test_resume_unknown_thread_and_error_never_leak_keys():
    client = TestClient(web_app.app)
    bad_resume = client.post("/resume", json={"thread_id": "missing-thread", "answers": "Software"})
    assert bad_resume.status_code == 404

    secret_val = "gsk_super_secret_should_never_leak"
    with patch("scout_agent.nodes.get_llm", side_effect=RuntimeError(f"boom {secret_val}")):
        err_resp = client.post("/start", json={"request": "Data Analyst, Bangalore"})

    assert err_resp.status_code == 502
    assert secret_val not in err_resp.text
