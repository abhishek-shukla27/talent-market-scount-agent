"""CLI runner for the Talent Market Scout Agent."""

import json
import sys
import uuid

from langgraph.types import Command

from scout_agent.graph import build_graph
from scout_agent.nodes import clean_input_text


def run_request(raw_request: str) -> dict:
    """Run the Talent Market Scout graph interactively on a hiring request."""
    graph = build_graph()
    config = {"configurable": {"thread_id": f"scout-{uuid.uuid4().hex[:8]}"}}

    cleaned_request = clean_input_text(raw_request)
    result = graph.invoke({"raw_request": cleaned_request}, config=config)

    while "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"][0].value
        print("\n--- Agent Paused for Clarification ---")
        print(interrupt_payload.get("message", "Please clarify your request:"))
        for i, q in enumerate(interrupt_payload.get("questions", []), start=1):
            print(f"  {i}. {q}")

        user_answer = clean_input_text(input("\nYour answer: "))
        result = graph.invoke(Command(resume=user_answer), config=config)

    return result


def print_fetch_summary(final_state: dict) -> None:
    """Print per-attempt fetch counts and up to 3 sample postings."""
    attempts = final_state.get("fetch_attempts", [])
    postings = final_state.get("postings", [])
    api_errors = final_state.get("api_errors", [])

    print("\n--- Fetch Attempts ---")
    if not attempts:
        print("  No fetch attempts recorded.")
    for att in attempts:
        err_suffix = f" | error: {att['error']}" if att.get("error") else ""
        print(
            f"  Attempt {att['attempt']}: query={att['query']} -> "
            f"returned={att['raw_returned']}, new_unique={att['new_unique']}, "
            f"total_unique={att['total_unique']}{err_suffix}"
        )

    if api_errors:
        print("\n--- API Warnings / Errors ---")
        for err in api_errors:
            print(f"  - {err}")

    print("\n--- Sample Postings (up to 3) ---")
    if not postings:
        print("  No postings found.")
    for idx, job in enumerate(postings[:3], start=1):
        sal_min = job.get("salary_min")
        sal_max = job.get("salary_max")
        predicted = " (predicted)" if job.get("salary_is_predicted") else ""
        salary_str = f"{sal_min} - {sal_max}{predicted}" if (sal_min or sal_max) else "Not disclosed"
        print(
            f"  {idx}. {job.get('title')} | {job.get('company') or 'Unknown company'} | "
            f"{job.get('location') or 'Unknown location'} | Salary: {salary_str}"
        )


def main() -> None:
    if len(sys.argv) > 1:
        request = " ".join(sys.argv[1:])
    else:
        request = input("Enter hiring request (e.g. 'Data Analyst, Bangalore' or 'Engineer, Texas'): ")
        if not clean_input_text(request):
            request = "Engineer, Texas"

    final_state = run_request(request)
    print_fetch_summary(final_state)

    stats = final_state.get("computed_stats", {})
    print(
        f"\n--- Analysis Info ---\n"
        f"  Batches processed: {stats.get('batches_processed', 0)} "
        f"(batch_size={stats.get('batch_size', 0)})"
    )

    print("\n--- Market Brief (Markdown) ---")
    print(final_state.get("brief_markdown", ""))

    print("\n--- Market Brief (JSON) ---")
    print(json.dumps(final_state.get("brief_json", {}), indent=2))


if __name__ == "__main__":
    main()
