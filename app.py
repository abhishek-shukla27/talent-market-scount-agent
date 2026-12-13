"""Minimal FastAPI web server for the Talent Market Scout Agent."""

from pathlib import Path
from typing import Any, Optional, Union
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from scout_agent.graph import build_graph
from scout_agent.nodes import clean_input_text

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# One shared MemorySaver and compiled graph so paused runs persist between HTTP requests.
CHECKPOINTER = MemorySaver()
GRAPH = build_graph(CHECKPOINTER)

app = FastAPI(title="Talent Market Scout Agent", version="1.0.0")


class StartRequest(BaseModel):
    """Payload for POST /start."""

    request: str = Field(description="Hiring request string, e.g. 'Data Analyst, Bangalore'.")


class ResumeRequest(BaseModel):
    """Payload for POST /resume."""

    thread_id: str = Field(min_length=1, description="Thread ID returned by POST /start.")
    answers: Union[str, list[str], dict[str, Any]] = Field(
        description="Clarification answer(s) provided by the user."
    )


def _safe_error_message(exc: Exception) -> str:
    """Map exceptions to clear user-facing messages without ever exposing secrets."""
    msg = str(exc)
    lower = msg.lower()
    if "groq_api_key" in lower:
        return "Server configuration error: GROQ_API_KEY is missing in .env."
    if "adzuna" in lower and ("401" in lower or "403" in lower or "missing" in lower):
        return "Adzuna API credentials are missing or invalid. Check .env."
    if "429" in lower or "rate limit" in lower:
        return "LLM rate limit reached. Please wait a few seconds and try again."
    if "connect" in lower or "timeout" in lower or "getaddrinfo" in lower:
        return "Could not reach external API. Check your internet connection and try again."
    return f"Request failed ({type(exc).__name__}). Check server logs for details."


def _format_graph_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    """Convert a LangGraph invoke result into a clean JSON response."""
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return {
            "status": "needs_clarification",
            "thread_id": thread_id,
            "message": payload.get("message", "Please clarify your hiring request."),
            "questions": payload.get("questions", []),
            "role": payload.get("current_role", ""),
            "location": payload.get("current_location", ""),
        }

    stats = result.get("computed_stats", {})
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief_json": result.get("brief_json"),
        "brief_markdown": result.get("brief_markdown", ""),
        "fetch_attempts": result.get("fetch_attempts", []),
        "api_errors": result.get("api_errors", []),
        "batches_processed": stats.get("batches_processed", 0),
    }


def _normalize_answers(answers: Union[str, list[str], dict[str, Any]]) -> str | dict[str, Any]:
    """Normalize user clarification answers from string, list, or dict."""
    if isinstance(answers, dict):
        return answers
    if isinstance(answers, list):
        cleaned_items = [clean_input_text(str(item)) for item in answers if clean_input_text(str(item))]
        return "; ".join(cleaned_items)
    return clean_input_text(str(answers))


@app.get("/")
def index() -> FileResponse:
    """Serve the single-file Tailwind + plain JS dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/start")
def start_run(payload: StartRequest) -> dict[str, Any]:
    """Start a new scout run; returns clarifying questions or the completed brief."""
    cleaned = clean_input_text(payload.request)
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="Please enter a hiring request (for example: 'Data Analyst, Bangalore').",
        )

    thread_id = f"web-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = GRAPH.invoke({"raw_request": cleaned}, config=config)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_safe_error_message(exc)) from exc

    return _format_graph_result(result, thread_id)


@app.post("/resume")
def resume_run(payload: ResumeRequest) -> dict[str, Any]:
    """Resume a paused run on the same thread_id with Command(resume=...)."""
    thread_id = payload.thread_id.strip()
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = GRAPH.get_state(config)
    if not snapshot or not snapshot.values or not snapshot.next:
        raise HTTPException(
            status_code=404,
            detail="Paused session not found or already completed. Please start a new search.",
        )

    resume_value = _normalize_answers(payload.answers)
    try:
        result = GRAPH.invoke(Command(resume=resume_value), config=config)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_safe_error_message(exc)) from exc

    return _format_graph_result(result, thread_id)
