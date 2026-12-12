"""LangGraph nodes, structured-output schemas, and routing for the Scout Agent."""

import re
from typing import Any, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from scout_agent.llm import get_llm
from scout_agent.state import FetchAttempt, ScoutState, SearchPlan
from scout_agent.tools import search_adzuna_jobs

MIN_UNIQUE_POSTINGS = 20
MAX_BROADEN_RETRIES = 2


class ClarityAssessment(BaseModel):
    """Structured output used by intake_node to parse and judge request clarity."""

    role: str = Field(description="Cleaned job title or role from the hiring request.")
    location: str = Field(description="Cleaned city, state, or country from the hiring request.")
    seniority: Optional[str] = Field(default=None, description="Seniority level if stated, else null.")
    work_mode: Optional[str] = Field(default=None, description="remote, hybrid, or on-site if stated, else null.")
    currency: Optional[str] = Field(default=None, description="3-letter currency code if stated, else null.")
    is_clear: bool = Field(
        description=(
            "True only when both the specific role/specialization and the target location "
            "(or remote scope) are specific enough to query a jobs API directly."
        )
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty list if is_clear is True.",
    )


class ClarificationMerge(BaseModel):
    """Structured output used by clarify_node to apply the user's resumed answer."""

    role: str = Field(description="Updated specific job title/role.")
    location: str = Field(description="Updated target location (city, state, or country).")
    seniority: Optional[str] = Field(default=None, description="Updated seniority if provided.")
    work_mode: Optional[str] = Field(default=None, description="Updated work mode if provided.")
    currency: Optional[str] = Field(default=None, description="Updated currency if provided.")
    is_vague: bool = Field(
        default=False,
        description="True if the user's answer was empty, 'any', 'not sure', or added no usable specifics.",
    )
    assumption_note: Optional[str] = Field(
        default=None,
        description="Short assumption recorded when the user's answer is vague.",
    )


def clean_input_text(value: str) -> str:
    """Strip surrounding quotes and collapse extra whitespace."""
    text = str(value or "").strip()
    # Repeatedly strip wrapping ASCII or curly quotes and whitespace around them.
    quote_chars = "\"'`“”‘’"
    while len(text) >= 2 and text[0] in quote_chars and text[-1] in quote_chars:
        text = text[1:-1].strip()
    text = text.strip(quote_chars).strip()
    return re.sub(r"\s+", " ", text)


def _guess_country_code(location: str) -> str:
    """Best-effort Adzuna country code inference."""
    loc = location.lower()
    if any(k in loc for k in ("bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pune", "chennai", "india")):
        return "in"
    if any(k in loc for k in ("london", "manchester", "birmingham", "uk", "united kingdom", "england")):
        return "gb"
    if any(k in loc for k in ("toronto", "vancouver", "montreal", "canada")):
        return "ca"
    if any(k in loc for k in ("sydney", "melbourne", "brisbane", "australia")):
        return "au"
    if any(k in loc for k in ("berlin", "munich", "germany")):
        return "de"
    return "us"


def _dedupe_postings(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Merge incoming postings into existing list without duplicates. Returns (merged, new_count)."""
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []

    def _key(p: dict[str, Any]) -> str:
        pid = str(p.get("id", "")).strip()
        if pid:
            return f"id:{pid}"
        title = clean_input_text(str(p.get("title", ""))).lower()
        company = clean_input_text(str(p.get("company", ""))).lower()
        loc = clean_input_text(str(p.get("location", ""))).lower()
        return f"sig:{title}|{company}|{loc}"

    for item in existing:
        k = _key(item)
        if k not in seen:
            seen.add(k)
            merged.append(item)

    new_count = 0
    for item in incoming:
        k = _key(item)
        if k not in seen:
            seen.add(k)
            merged.append(item)
            new_count += 1

    return merged, new_count


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Step 1: Clean the hiring request and use LLM structured output to check clarity."""
    raw_request = clean_input_text(state.get("raw_request", ""))

    llm = get_llm(temperature=0.0).with_structured_output(ClarityAssessment)
    assessment: ClarityAssessment = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a talent market intake analyst. Extract the hiring role, location, and optional "
                    "details (seniority, work_mode, currency) from the user's request.\n"
                    "Decide whether the request is clear enough to search job postings immediately:\n"
                    "- Clear examples: 'Data Analyst, Bangalore', 'Senior Backend Engineer, Austin TX, remote'.\n"
                    "- Ambiguous examples: 'Engineer, Texas' (generic role like Engineer/Developer/Analyst without "
                    "specialization, OR broad state/country like Texas/India when a city or scope helps, OR missing role/location).\n"
                    "If is_clear is False, provide 1 to 3 concise, targeted clarifying questions. "
                    "If is_clear is True, return an empty questions list."
                )
            ),
            HumanMessage(content=f"Hiring request: {raw_request}"),
        ]
    )

    role = clean_input_text(state.get("role") or assessment.role)
    location = clean_input_text(state.get("location") or assessment.location)
    seniority = state.get("seniority") or assessment.seniority
    work_mode = state.get("work_mode") or assessment.work_mode
    currency = state.get("currency") or assessment.currency

    questions = [clean_input_text(q) for q in assessment.questions if clean_input_text(q)][:3]
    is_clear = assessment.is_clear and bool(role)
    if not is_clear and not questions:
        questions = ["Could you specify the exact role specialization and target city or remote scope?"]

    needs_clarification = (not is_clear) and (not state.get("clarification_completed", False))

    return {
        "raw_request": raw_request,
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "needs_clarification": needs_clarification,
        "clarifying_questions": questions,
        "clarification_completed": state.get("clarification_completed", False),
        "postings": state.get("postings", []),
        "fetch_attempts": state.get("fetch_attempts", []),
        "retry_count": state.get("retry_count", 0),
        "enough_postings": state.get("enough_postings", False),
        "api_errors": state.get("api_errors", []),
        "batch_analyses": state.get("batch_analyses", []),
        "computed_stats": state.get("computed_stats", {}),
        "assumptions": state.get("assumptions", []),
    }


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Step 2 (HITL): Pause with interrupt() for user clarification and resume into state."""
    questions = state.get("clarifying_questions", [])

    # Pause here on initial run; when resumed with Command(resume=...), interrupt() returns the answer.
    answer = interrupt(
        {
            "message": "Please clarify the hiring request so we can run an accurate market search.",
            "questions": questions,
            "current_role": state.get("role", ""),
            "current_location": state.get("location", ""),
        }
    )

    assumptions = list(state.get("assumptions", []))
    role = state.get("role", "")
    location = state.get("location", "")
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    currency = state.get("currency")

    if isinstance(answer, dict):
        role = clean_input_text(str(answer.get("role", role))) or role
        location = clean_input_text(str(answer.get("location", location))) or location
        seniority = answer.get("seniority", seniority)
        work_mode = answer.get("work_mode", work_mode)
        currency = answer.get("currency", currency)
        answer_text = clean_input_text(str(answer))
    else:
        answer_text = clean_input_text(str(answer or ""))
        llm = get_llm(temperature=0.0).with_structured_output(ClarificationMerge)
        merged: ClarificationMerge = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Update the hiring request fields using the user's clarification answer. "
                        "Keep existing values if not overridden. If the answer is vague (e.g. 'any', "
                        "'not sure', empty), set is_vague=True and write a short assumption_note."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Current role: {role}\n"
                        f"Current location: {location}\n"
                        f"Current seniority: {seniority}\n"
                        f"Current work_mode: {work_mode}\n"
                        f"Current currency: {currency}\n"
                        f"Questions asked: {questions}\n"
                        f"User answer: {answer_text}"
                    )
                ),
            ]
        )
        role = clean_input_text(merged.role) or role
        location = clean_input_text(merged.location) or location
        seniority = merged.seniority or seniority
        work_mode = merged.work_mode or work_mode
        currency = merged.currency or currency
        if merged.is_vague:
            assumptions.append(
                merged.assumption_note
                or f"Clarification answer was vague ('{answer_text or 'empty'}'); proceeding with broad defaults."
            )

    return {
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
        "clarification_answers": answer_text,
        "clarification_completed": True,
        "needs_clarification": False,
        "assumptions": assumptions,
    }


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3a: Draft an initial search plan from the clarified request."""
    role = clean_input_text(state.get("role", "")) or "General"
    location = clean_input_text(state.get("location", ""))
    seniority = state.get("seniority")

    title_variants = [role]
    if seniority and seniority.lower() not in role.lower():
        title_variants.append(f"{seniority} {role}")

    plan: SearchPlan = {
        "title_variants": title_variants,
        "location": location,
        "country_code": _guess_country_code(location),
        "days_back": 30,
        "target_count": MIN_UNIQUE_POSTINGS,
        "broaden_notes": [],
    }
    return {"search_plan": plan}


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Step 3b: Bind search_adzuna_jobs to the LLM, run tool calls, dedupe, and check count."""
    plan = state.get("search_plan", {})
    existing_postings = list(state.get("postings", []))
    attempts = list(state.get("fetch_attempts", []))
    api_errors = list(state.get("api_errors", []))
    retry_count = state.get("retry_count", 0)

    llm_with_tools = get_llm(temperature=0.0).bind_tools([search_adzuna_jobs])
    response = llm_with_tools.invoke(
        [
            SystemMessage(
                content=(
                    "You are gathering real job postings via the search_adzuna_jobs tool. "
                    "Choose the best tool arguments (what, where, country, max_days_old, results_per_page, page). "
                    "Use results_per_page=50. "
                    "If retry_count > 0, follow the broaden_notes in the search plan to cast a wider net "
                    "(e.g., simpler job title, broader location or empty where for country-wide, higher max_days_old)."
                )
            ),
            HumanMessage(
                content=(
                    f"Role: {state.get('role', '')}\n"
                    f"Location: {state.get('location', '')}\n"
                    f"Seniority: {state.get('seniority')}\n"
                    f"Work mode: {state.get('work_mode')}\n"
                    f"Search plan: {plan}\n"
                    f"Retry count: {retry_count}\n"
                    f"Current unique postings collected: {len(existing_postings)} "
                    f"(target minimum: {MIN_UNIQUE_POSTINGS})."
                )
            ),
        ]
    )

    tool_calls = getattr(response, "tool_calls", None) or []
    if not tool_calls:
        # Fallback if the model replied with text instead of a tool call.
        title_variants = plan.get("title_variants") or [state.get("role", "")]
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "what": title_variants[0],
                    "where": plan.get("location", ""),
                    "country": plan.get("country_code", "us"),
                    "max_days_old": plan.get("days_back", 30),
                    "results_per_page": 50,
                    "page": 1,
                },
            }
        ]

    merged_postings = existing_postings
    for call in tool_calls:
        args = dict(call.get("args", {}))
        tool_result = search_adzuna_jobs.invoke(args)

        raw_results = tool_result.get("results", []) if isinstance(tool_result, dict) else []
        raw_returned = len(raw_results)
        error_msg = tool_result.get("error") if isinstance(tool_result, dict) else "Invalid tool output"

        if error_msg:
            api_errors.append(error_msg)

        merged_postings, new_unique = _dedupe_postings(merged_postings, raw_results)
        attempts.append(
            FetchAttempt(
                attempt=len(attempts) + 1,
                query=args,
                raw_returned=raw_returned,
                new_unique=new_unique,
                total_unique=len(merged_postings),
                error=error_msg,
            )
        )

    enough = len(merged_postings) >= MIN_UNIQUE_POSTINGS
    return {
        "postings": merged_postings,
        "fetch_attempts": attempts,
        "api_errors": api_errors,
        "enough_postings": enough,
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3c: Broaden the search plan and increment retry_count (capped at 2)."""
    retry_count = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan", {}))
    notes = list(plan.get("broaden_notes", []))
    role = clean_input_text(state.get("role", ""))

    if retry_count == 1:
        plan["days_back"] = max(plan.get("days_back", 30), 60)
        plan["title_variants"] = [role]
        notes.append("Retry 1: dropped strict modifiers and extended max_days_old to 60.")
    else:
        plan["days_back"] = max(plan.get("days_back", 60), 90)
        plan["location"] = ""
        notes.append("Retry 2: widened location to country-wide and extended max_days_old to 90.")

    plan["broaden_notes"] = notes
    return {
        "retry_count": retry_count,
        "search_plan": plan,
    }


def analyse_batches_node(state: ScoutState) -> dict[str, Any]:
    """Step 4 (Phase 3 placeholder): Summarizes fetched posting counts until Phase 3."""
    postings = state.get("postings", [])
    return {
        "computed_stats": {
            "total_postings": len(postings),
            "note": "Phase 2 complete — batched analysis and salary stats will be added in Phase 3.",
        }
    }


def write_brief_node(state: ScoutState) -> dict[str, Any]:
    """Step 5 (Phase 3 placeholder): Formats Phase 2 fetch summary until Phase 3."""
    role = state.get("role", "")
    location = state.get("location", "")
    postings = state.get("postings", [])
    attempts = state.get("fetch_attempts", [])
    api_errors = state.get("api_errors", [])
    assumptions = list(state.get("assumptions", []))

    if len(postings) < MIN_UNIQUE_POSTINGS and state.get("retry_count", 0) >= MAX_BROADEN_RETRIES:
        assumptions.append(
            f"Only {len(postings)} unique postings found after {MAX_BROADEN_RETRIES} broaden retries; "
            "brief should note thin market evidence."
        )

    brief_json = {
        "status": "phase_2_fetch_complete",
        "role": role,
        "location": location,
        "postings_count": len(postings),
        "retry_count": state.get("retry_count", 0),
        "fetch_attempts": attempts,
        "api_errors": api_errors,
        "assumptions": assumptions,
    }
    brief_markdown = (
        f"# Talent Market Brief (Phase 2 Fetch Summary)\n\n"
        f"- **Role**: {role}\n"
        f"- **Location**: {location or 'Unspecified'}\n"
        f"- **Unique Postings Collected**: {len(postings)}\n"
        f"- **Broaden Retries Used**: {state.get('retry_count', 0)}\n"
        f"- **API Errors**: {api_errors or 'None'}\n"
    )
    return {
        "assumptions": assumptions,
        "brief_json": brief_json,
        "brief_markdown": brief_markdown,
    }


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Conditional edge 1: pause for clarification if ambiguous and not yet clarified."""
    if state.get("needs_clarification") and not state.get("clarification_completed"):
        return "clarify"
    return "plan_search"


def route_after_fetch(state: ScoutState) -> Literal["broaden_search", "analyse_batches"]:
    """Conditional edge 2: broaden and retry up to 2 times if fewer than 20 unique postings."""
    if not state.get("enough_postings") and state.get("retry_count", 0) < MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "analyse_batches"
