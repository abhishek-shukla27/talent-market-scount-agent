"""Typed state schema for the Talent Market Scout Agent."""

from typing import Any, Optional
from typing_extensions import TypedDict


class SearchPlan(TypedDict, total=False):
    """Structured search plan drafted before calling the jobs API."""

    title_variants: list[str]
    location: str
    country_code: str
    days_back: int
    target_count: int
    broaden_notes: list[str]


class FetchAttempt(TypedDict):
    """Summary of one fetch attempt for reporting and debugging."""

    attempt: int
    query: dict[str, Any]
    raw_returned: int
    total_available: Optional[int]
    new_unique: int
    total_unique: int
    error: Optional[str]


class ScoutState(TypedDict, total=False):
    """Explicit LangGraph state shared across all nodes in the Scout Agent.

    Grouped by lifecycle stage so every field can be explained clearly:
    1. Intake: user hiring request and parsed attributes
    2. Clarification (HITL): ambiguity flag, questions, and user's resumed answer
    3. Search & Fetch: search plan, deduplicated postings, attempt log, retry tracking, API errors
    4. Analysis & Brief: intermediate batch findings, Python-computed stats, final outputs
    """

    # 1. Intake
    raw_request: str
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    # 2. Clarification (Human-in-the-loop)
    needs_clarification: bool
    clarifying_questions: list[str]
    clarification_answers: Optional[str]
    clarification_completed: bool

    # 3. Search & Fetch
    search_plan: SearchPlan
    postings: list[dict[str, Any]]
    adzuna_total_count: Optional[int]
    fetch_attempts: list[FetchAttempt]
    retry_count: int
    enough_postings: bool
    api_errors: list[str]

    # 4. Analysis & Brief
    batch_analyses: list[dict[str, Any]]
    computed_stats: dict[str, Any]
    brief_json: Optional[dict[str, Any]]
    brief_markdown: str
    assumptions: list[str]
