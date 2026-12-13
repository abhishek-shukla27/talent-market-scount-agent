"""Phase 4 tests: CLI argument parsing, --save-dir outputs, and blank env-var safety."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from main import main, parse_args, save_run_outputs
from scout_agent.analysis import BatchAnalysisResult
from scout_agent.nodes import (
    ClarificationMerge,
    ClarityAssessment,
    LLMBriefNarrative,
    analyse_batches_node,
)


def test_parse_args_supports_request_and_save_dir():
    args = parse_args(["Data Analyst, Bangalore", "--save-dir", "samples/clear_request"])
    assert args.request == ["Data Analyst, Bangalore"]
    assert args.save_dir == "samples/clear_request"


def test_save_run_outputs_clear_and_ambiguous(tmp_path: Path):
    clear_dir = tmp_path / "clear"
    clear_state = {
        "brief_json": {"role": "Data Analyst", "location": "Bangalore"},
        "brief_markdown": "# Brief\n",
        "clarification_completed": False,
    }
    clear_paths = save_run_outputs(clear_state, clear_dir)
    assert {p.name for p in clear_paths} == {"brief.json", "brief.md"}
    assert json.loads((clear_dir / "brief.json").read_text(encoding="utf-8"))["role"] == "Data Analyst"

    ambig_dir = tmp_path / "ambig"
    ambig_state = {
        "raw_request": "Engineer, Texas",
        "role": "Software Engineer",
        "location": "Austin",
        "clarifying_questions": ["What track?", "Which city?"],
        "clarification_answers": "Software Engineer in Austin",
        "clarification_completed": True,
        "assumptions": [],
        "brief_json": {"role": "Software Engineer", "location": "Austin"},
        "brief_markdown": "# Brief\n",
    }
    ambig_paths = save_run_outputs(ambig_state, ambig_dir)
    assert {p.name for p in ambig_paths} == {
        "brief.json",
        "brief.md",
        "clarification.json",
        "clarification.md",
    }
    saved_clar = json.loads((ambig_dir / "clarification.json").read_text(encoding="utf-8"))
    assert saved_clar["questions_asked"] == ["What track?", "Which city?"]
    assert saved_clar["answers_given"] == "Software Engineer in Austin"


def test_blank_batch_env_vars_do_not_crash():
    with patch.dict("os.environ", {"ANALYSIS_BATCH_SIZE": "", "ANALYSIS_BATCH_DELAY": ""}):
        result = analyse_batches_node({"postings": [], "search_plan": {"country_code": "us"}})
    assert result["computed_stats"]["batches_processed"] == 0
    assert result["computed_stats"]["batch_size"] == 15


def test_cli_main_ambiguous_saves_questions_answers_and_brief(tmp_path: Path):
    class _FakeStructured:
        def __init__(self, schema):
            self._schema = schema

        def invoke(self, _messages):
            if self._schema is ClarityAssessment:
                return ClarityAssessment(
                    role="Engineer",
                    location="Texas",
                    is_clear=False,
                    questions=["Which engineering track?", "Which Texas city?"],
                )
            if self._schema is ClarificationMerge:
                return ClarificationMerge(
                    role="Software Engineer",
                    location="Austin, TX",
                    is_vague=False,
                )
            if self._schema is BatchAnalysisResult:
                return BatchAnalysisResult(postings=[], key_themes=["Active demand"])
            return LLMBriefNarrative(
                summary="Active hiring for Software Engineers in Austin.",
                demand_finding="20 postings found.",
                compensation_finding="No non-predicted salaries disclosed.",
                skills_finding="Python and SQL requested.",
                employer_finding="Multiple employers hiring.",
                suggested_job_title="Software Engineer",
                hiring_outlook_rating="Competitive",
                hiring_outlook_reason="Steady competition across Austin employers.",
            )

    class _FakeBound:
        def invoke(self, _messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Software Engineer", "where": "Austin", "country": "us"},
                    }
                ]
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured(schema)

        def bind_tools(self, _tools):
            return _FakeBound()

    jobs = [
        {"id": str(i), "title": "Software Engineer", "company": {"display_name": "Acme"}, "location": {"display_name": "Austin, TX"}}
        for i in range(20)
    ]

    out_dir = tmp_path / "ambig_run"
    with (
        patch("scout_agent.nodes.get_llm", return_value=_FakeLLM()),
        patch("scout_agent.analysis.get_llm", return_value=_FakeLLM()),
        patch("scout_agent.tools.requests.get", return_value=SimpleNamespace(status_code=200, json=lambda: {"count": 20, "results": jobs})),
        patch("builtins.input", return_value="Software Engineer in Austin"),
        patch.dict("os.environ", {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key", "ANALYSIS_BATCH_DELAY": "0"}),
    ):
        main(["Engineer, Texas", "--save-dir", str(out_dir)])

    assert (out_dir / "brief.json").exists()
    assert (out_dir / "brief.md").exists()
    assert (out_dir / "clarification.json").exists()
    assert (out_dir / "clarification.md").exists()
