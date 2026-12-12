"""Phase 1 tests: quote stripping, LLM structured clarity check, interrupt/resume."""

from types import SimpleNamespace
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout_agent.analysis import BatchAnalysisResult
from scout_agent.graph import build_graph
from scout_agent.nodes import (
    ClarificationMerge,
    ClarityAssessment,
    LLMBriefNarrative,
    clean_input_text,
)


def _default_narrative() -> LLMBriefNarrative:
    return LLMBriefNarrative(
        summary="Healthy hiring market with active employer demand.",
        demand_finding="Multiple recent postings found.",
        compensation_finding="Limited non-predicted salary data disclosed.",
        skills_finding="SQL and Python appear most often.",
        employer_finding="Hiring is spread across multiple employers.",
        suggested_job_title="Data Analyst",
        hiring_outlook_rating="Competitive",
        hiring_outlook_reason="Steady demand across several employers.",
    )


class _FakeStructuredLLM:
    def __init__(self, output):
        self._output = output

    def invoke(self, _messages):
        return self._output


class _FakeLLM:
    def __init__(self, structured_outputs=None, tool_calls=None):
        self._structured_outputs = {
            BatchAnalysisResult: BatchAnalysisResult(postings=[], key_themes=["Active market"]),
            LLMBriefNarrative: _default_narrative(),
            **(structured_outputs or {}),
        }
        self._tool_calls = tool_calls or []

    def with_structured_output(self, schema):
        return _FakeStructuredLLM(self._structured_outputs[schema])

    def bind_tools(self, _tools):
        return _FakeToolLLM(self._tool_calls)


class _FakeToolLLM:
    def __init__(self, tool_calls):
        self._tool_calls = tool_calls

    def invoke(self, _messages):
        return SimpleNamespace(tool_calls=self._tool_calls)


def test_clean_input_text_strips_quotes_and_extra_spaces():
    assert clean_input_text('  "Engineer,Texas"  ') == "Engineer,Texas"
    assert clean_input_text("'Data   Analyst,  Bangalore'") == "Data Analyst, Bangalore"


def test_clear_request_skips_clarify():
    fake_llm = _FakeLLM(
        structured_outputs={
            ClarityAssessment: ClarityAssessment(
                role="Data Analyst",
                location="Bangalore",
                is_clear=True,
                questions=[],
            )
        },
        tool_calls=[
            {
                "name": "search_adzuna_jobs",
                "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"},
            }
        ],
    )
    sample_jobs = [
        {"id": str(i), "title": f"Data Analyst {i}", "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"}}
        for i in range(25)
    ]

    with (
        patch("scout_agent.nodes.get_llm", return_value=fake_llm),
        patch("scout_agent.analysis.get_llm", return_value=fake_llm),
        patch("scout_agent.tools.requests.get") as mock_get,
        patch.dict("os.environ", {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        mock_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {"count": 25, "results": sample_jobs},
        )
        graph = build_graph(MemorySaver())
        config = {"configurable": {"thread_id": "test-clear-1"}}
        result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert "__interrupt__" not in result
    assert result["role"] == "Data Analyst"
    assert result["location"] == "Bangalore"
    assert result["needs_clarification"] is False
    assert result["search_plan"]["country_code"] == "in"
    assert len(result["postings"]) == 25


def test_quoted_ambiguous_request_pauses_and_resumes_on_same_thread():
    intake_llm = _FakeLLM(
        structured_outputs={
            ClarityAssessment: ClarityAssessment(
                role="Engineer",
                location="Texas",
                is_clear=False,
                questions=[
                    "What engineering discipline (Software, Civil, Mechanical)?",
                    "Which Texas city or the whole state?",
                ],
            ),
            ClarificationMerge: ClarificationMerge(
                role="Software Engineer",
                location="Austin",
                seniority="senior",
                work_mode="hybrid",
                is_vague=False,
            ),
        },
        tool_calls=[
            {
                "name": "search_adzuna_jobs",
                "args": {"what": "Software Engineer", "where": "Austin", "country": "us"},
            }
        ],
    )
    sample_jobs = [
        {"id": str(i), "title": f"Software Engineer {i}", "company": {"display_name": "Beta"}, "location": {"display_name": "Austin"}}
        for i in range(22)
    ]

    with (
        patch("scout_agent.nodes.get_llm", return_value=intake_llm),
        patch("scout_agent.analysis.get_llm", return_value=intake_llm),
        patch("scout_agent.tools.requests.get") as mock_get,
        patch.dict("os.environ", {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        mock_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {"count": 22, "results": sample_jobs},
        )
        graph = build_graph(MemorySaver())
        config = {"configurable": {"thread_id": "test-ambig-1"}}

        paused = graph.invoke({"raw_request": clean_input_text('"Engineer,Texas"')}, config=config)

        assert "__interrupt__" in paused
        payload = paused["__interrupt__"][0].value
        assert payload["current_role"] == "Engineer"
        assert payload["current_location"] == "Texas"
        assert 1 <= len(payload["questions"]) <= 3
        assert graph.get_state(config).next == ("clarify",)

        resumed = graph.invoke(
            Command(resume="Software Engineer in Austin, senior, hybrid"),
            config=config,
        )

    assert "__interrupt__" not in resumed
    assert resumed["clarification_completed"] is True
    assert resumed["role"] == "Software Engineer"
    assert resumed["location"] == "Austin"
    assert resumed["seniority"] == "senior"
    assert resumed["work_mode"] == "hybrid"
    assert resumed["clarification_answers"] == "Software Engineer in Austin, senior, hybrid"
    assert len(resumed["postings"]) == 22


def test_vague_clarification_answer_records_assumption():
    fake_llm = _FakeLLM(
        structured_outputs={
            ClarityAssessment: ClarityAssessment(
                role="Engineer",
                location="Texas",
                is_clear=False,
                questions=["What specialization?"],
            ),
            ClarificationMerge: ClarificationMerge(
                role="Engineer",
                location="Texas",
                is_vague=True,
                assumption_note="Clarification answer was vague ('any'); using broad defaults.",
            ),
        },
        tool_calls=[
            {
                "name": "search_adzuna_jobs",
                "args": {"what": "Engineer", "where": "Texas", "country": "us"},
            }
        ],
    )
    sample_jobs = [
        {"id": str(i), "title": f"Engineer {i}", "company": {"display_name": "Co"}, "location": {"display_name": "Texas"}}
        for i in range(20)
    ]

    with (
        patch("scout_agent.nodes.get_llm", return_value=fake_llm),
        patch("scout_agent.analysis.get_llm", return_value=fake_llm),
        patch("scout_agent.tools.requests.get") as mock_get,
        patch.dict("os.environ", {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        mock_get.return_value = SimpleNamespace(
            status_code=200,
            json=lambda: {"count": 20, "results": sample_jobs},
        )
        graph = build_graph(MemorySaver())
        config = {"configurable": {"thread_id": "test-vague-1"}}

        paused = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
        assert "__interrupt__" in paused

        resumed = graph.invoke(Command(resume="any"), config=config)

    assert "__interrupt__" not in resumed
    assert resumed["clarification_completed"] is True
    assert any("vague" in a.lower() for a in resumed["assumptions"])
