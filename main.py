"""CLI runner for the Talent Market Scout Agent."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Optional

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


def save_run_outputs(final_state: dict, save_dir: str | Path) -> list[Path]:
    """Save brief JSON, brief Markdown, and (if triggered) clarification Q&A to save_dir."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    brief_json_path = out_dir / "brief.json"
    brief_json_path.write_text(
        json.dumps(final_state.get("brief_json", {}), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    saved.append(brief_json_path)

    brief_md_path = out_dir / "brief.md"
    brief_md_path.write_text(final_state.get("brief_markdown", ""), encoding="utf-8")
    saved.append(brief_md_path)

    if final_state.get("clarification_completed"):
        clarification_data = {
            "raw_request": final_state.get("raw_request", ""),
            "questions_asked": final_state.get("clarifying_questions", []),
            "answers_given": final_state.get("clarification_answers", ""),
            "resolved_role": final_state.get("role", ""),
            "resolved_location": final_state.get("location", ""),
            "seniority": final_state.get("seniority"),
            "work_mode": final_state.get("work_mode"),
            "currency": final_state.get("currency"),
            "assumptions": final_state.get("assumptions", []),
        }
        clar_json_path = out_dir / "clarification.json"
        clar_json_path.write_text(
            json.dumps(clarification_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        saved.append(clar_json_path)

        lines = [
            "# Clarification Transcript",
            "",
            f"- **Original Request**: {clarification_data['raw_request']}",
            "- **Questions Asked**:",
        ]
        for idx, q in enumerate(clarification_data["questions_asked"], start=1):
            lines.append(f"  {idx}. {q}")
        lines.extend(
            [
                f"- **User Answer**: {clarification_data['answers_given'] or 'None'}",
                f"- **Resolved Role**: {clarification_data['resolved_role']}",
                f"- **Resolved Location**: {clarification_data['resolved_location']}",
            ]
        )
        if clarification_data["assumptions"]:
            lines.append("- **Assumptions**:")
            for note in clarification_data["assumptions"]:
                lines.append(f"  - {note}")

        clar_md_path = out_dir / "clarification.md"
        clar_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved.append(clar_md_path)

    return saved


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


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument(
        "request",
        nargs="*",
        help="Hiring request text (e.g. 'Data Analyst, Bangalore' or 'Engineer, Texas').",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory to save brief.json, brief.md, and clarification Q&A files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.request:
        request = " ".join(args.request)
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

    if args.save_dir:
        saved_paths = save_run_outputs(final_state, args.save_dir)
        print("\n--- Saved Outputs ---")
        for path in saved_paths:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
