# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief (JSON and Markdown) using live job postings from the Adzuna Jobs API.

## What It Does

1. **Intake & Clarity Check**: Cleans surrounding quotes/whitespace from the hiring request and uses an LLM with Pydantic structured output (`ClarityAssessment`) to extract `role`, `location`, and optional details (`seniority`, `work_mode`, `currency`), and decide whether the request is clear enough to search.
2. **Human-in-the-Loop Clarification**: If the request is ambiguous (e.g., `"Engineer, Texas"`), the graph pauses via LangGraph `interrupt()`, asks 1–3 targeted clarifying questions, and resumes on the same `thread_id` with `Command(resume=...)` using `MemorySaver`.
3. **Search Plan & Tool Calling**: Builds a `SearchPlan` and invokes `fetch_postings_node`, which binds `@tool search_adzuna_jobs` to the model (`bind_tools`) so the LLM selects Adzuna query arguments.
4. **Deduplication & Broaden Loop**: Deduplicates results by Adzuna job ID (or normalized `title|company|location`). If fewer than `20` unique postings are collected, `broaden_search` widens the search plan and retries at most **2 times** before continuing with whatever postings were gathered.
5. **Batched Skill Extraction & Python Statistics**:
   - Splits postings into batches (`ANALYSIS_BATCH_SIZE`, default `15`) for structured LLM skill extraction (`BatchAnalysisResult`) with rate-limit retry/backoff (`invoke_with_retry`) and inter-batch pacing (`ANALYSIS_BATCH_DELAY`), then merges results in Python.
   - Normalizes skill spelling variants (e.g., `Postgres` -> `PostgreSQL`, `JS` -> `JavaScript`, `PowerBI` -> `Power BI`) and counts each skill **at most once per posting**.
   - Computes posting counts, recency buckets, top employers, pay-disclosure share, and annual salary `min`/`q1`/`median`/`q3`/`max` in **Python** (one currency per country endpoint, **excluding** `salary_is_predicted` postings). When `< 3` non-predicted salaries exist, quartiles are omitted and no salary numbers are invented.
6. **Structured Brief Output**: Validates the final report through the Pydantic `MarketBrief` model and produces both JSON and Markdown.

## Graph Architecture

```mermaid
flowchart TD
    START([START]) --> intake[intake: clean input + ClarityAssessment]
    intake -->|needs_clarification| clarify[clarify: interrupt / Command resume]
    intake -->|clear| plan_search[plan_search: draft SearchPlan]
    clarify --> plan_search
    plan_search --> fetch_postings[fetch_postings: LLM bind_tools + Adzuna + dedupe]
    fetch_postings -->|"< 20 unique & retry_count < 2"| broaden_search[broaden_search: widen query, retry_count++]
    broaden_search --> fetch_postings
    fetch_postings -->|">= 20 unique or retries exhausted"| analyse_batches[analyse_batches: Python stats + batched skills]
    analyse_batches --> write_brief[write_brief: MarketBrief JSON + Markdown]
    write_brief --> END([END])
```

## Setup

> Tested on Python 3.14.

1. Create and activate a virtual environment:
   ```powershell
   py -3.14 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies into `.venv`:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   Variables in `.env`:
   - `GROQ_API_KEY` (required): Groq API key
   - `GROQ_MODEL` (optional, default `openai/gpt-oss-120b`): Groq model name
   - `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` (required): Adzuna API credentials
   - `ANALYSIS_BATCH_SIZE` (optional, default `15`): postings per LLM analysis batch
   - `ANALYSIS_BATCH_DELAY` (optional, default `1.0`): seconds waited between batches

## How to Run

### Web UI (FastAPI + Tailwind)

Start the web server:
```powershell
.venv\Scripts\python.exe -m uvicorn app:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.
- `POST /start` runs the graph and returns either clarifying questions (`status: "needs_clarification"`) or the completed brief (`status: "completed"`) along with a `thread_id`.
- `POST /resume` resumes the paused `thread_id` with `Command(resume=...)` using the shared `MemorySaver` checkpointer.
- The dashboard displays the summary, hiring outlook badge, salary recommendation, top skills, confidence-tagged insights, run notes, and JSON/Markdown download buttons.

### CLI

Clear request (goes straight through without pausing) and save outputs:
```powershell
.venv\Scripts\python.exe main.py "Data Analyst, Bangalore" --save-dir samples/clear_request
```

Ambiguous request (pauses for clarifying questions, resumes interactively, and saves `clarification.json`, `clarification.md`, `brief.json`, and `brief.md`):
```powershell
.venv\Scripts\python.exe main.py "Engineer, Texas" --save-dir samples/ambiguous_request
```

Interactive prompt (asks for the hiring request):
```powershell
.venv\Scripts\python.exe main.py
```

Run tests:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Confidence Thresholds

Confidence tags are computed in Python (`compute_insight_confidences` in `scout_agent/analysis.py`) from **both** supporting posting count and evidence consistency:

| Base Tag | Supporting Postings | Meaning |
| --- | --- | --- |
| `High` | `>= 25` | Strong sample across many postings; safe to share |
| `Medium` | `10 - 24` | Partial evidence; share with a caveat |
| `Low` | `< 10` | Thin evidence; directional only |

Consistency checks downgrade a dimension one level (`High -> Medium` or `Medium -> Low`) when evidence is mixed or noisy:
- **Demand & Volume**: `< 50%` dated within 30 days, `> 30%` undated, or `> 35%` irrelevant postings removed.
- **Compensation**: `IQR / median > 0.60` or mixed hourly/monthly pay periods. Bands with `< 10` non-predicted disclosures are explicitly labeled directional.
- **Skills**: top skill appears in `< 20%` of postings.
- **Top Employers**: `< 70%` of postings list a named employer.

## Sample Runs

- `samples/clear_request/`: `"Data Analyst, Bangalore"` (`brief.json`, `brief.md`)
- `samples/ambiguous_request/`: `"Engineer, Texas"` (`clarification.json`, `clarification.md`, `brief.json`, `brief.md`)

## Known Limitations

- **In-memory checkpointer**: Uses LangGraph `MemorySaver`, so pause/resume state lives only within the running CLI process and does not persist across separate invocations.
- **Salary sparsity on Adzuna**: Many Adzuna listings either omit pay or provide `salary_is_predicted` estimates (which are excluded), often leaving `< 10` real salary disclosures and `Low` compensation confidence.
- **Country & pay-period heuristics**: `_guess_country_code` maps a fixed set of common cities/countries and falls back to `"us"` (though the LLM tool call can override `country`). Hourly/monthly pay conversion uses numeric thresholds (`< 200` for non-INR) and description phrase matching (`"per hour"`, `"per month"`), which can miss non-standard pay formatting.
- **Single-page default per tool call**: `fetch_postings_node` instructs `results_per_page=50`, so typical runs fetch 50–150 postings depending on how many tool calls/retries occur.
- **Skill canonicalization**: Known variants map via `SKILL_ALIASES`; less common abbreviations rely on LLM normalization.
- **CLI + minimal single-page web UI**: Includes a FastAPI + plain JS/Tailwind CDN dashboard (`app.py`, `static/index.html`) and CLI (`main.py`); no `Send`-based parallel batching or long-term LangGraph `Store` cross-run memory is included.
