"""LangChain tools for fetching job postings from the Adzuna API."""

import os
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
SUPPORTED_COUNTRIES = {"us", "gb", "in", "ca", "au", "de", "fr", "nl", "nz", "sg", "za"}


def _normalize_posting(raw: dict[str, Any], country: str = "us") -> dict[str, Any]:
    """Extract a clean, consistent subset of fields from an Adzuna job result."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    return {
        "id": str(raw.get("id", "")).strip(),
        "title": str(raw.get("title", "")).strip(),
        "company": str(company.get("display_name", "")).strip() if isinstance(company, dict) else "",
        "location": str(location.get("display_name", "")).strip() if isinstance(location, dict) else "",
        "country": country,
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "created": raw.get("created"),
        "redirect_url": raw.get("redirect_url", ""),
        "description": str(raw.get("description", "")).strip(),
    }


@tool
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> dict[str, Any]:
    """Search live job postings using the Adzuna Jobs API.

    Args:
        what: Job title or keywords to search for (e.g. 'Data Analyst', 'Software Engineer').
        where: City, state, or region (e.g. 'Bangalore', 'Austin', 'Texas'). Leave empty for nationwide.
        country: Two-letter Adzuna country code ('us', 'in', 'gb', 'ca', 'au', etc.).
        max_days_old: Maximum age of postings in days (e.g. 30 or 60).
        results_per_page: Number of postings to request per call (1 to 50).
        page: 1-based result page number.
    """
    load_dotenv()
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()

    if not app_id or not app_key:
        return {
            "ok": False,
            "error": "Missing Adzuna credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY not configured).",
            "count": 0,
            "results": [],
        }

    country_code = country.strip().lower()
    if country_code not in SUPPORTED_COUNTRIES:
        country_code = "us"

    clamped_per_page = max(1, min(int(results_per_page), 50))
    clamped_page = max(1, int(page))
    clamped_days = max(1, int(max_days_old))

    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{clamped_page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what.strip(),
        "results_per_page": clamped_per_page,
        "max_days_old": clamped_days,
    }
    if where and where.strip():
        params["where"] = where.strip()

    try:
        response = requests.get(url, params=params, timeout=15)
    except requests.Timeout:
        return {
            "ok": False,
            "error": "Adzuna API request timed out after 15s.",
            "count": 0,
            "results": [],
        }
    except requests.RequestException as exc:
        # Never surface request URL/params in case query params contain credentials.
        return {
            "ok": False,
            "error": f"Adzuna API network error ({type(exc).__name__}).",
            "count": 0,
            "results": [],
        }

    if response.status_code in (401, 403):
        return {
            "ok": False,
            "error": f"Adzuna API authentication failed (HTTP {response.status_code}). Check ADZUNA_APP_ID/ADZUNA_APP_KEY.",
            "count": 0,
            "results": [],
        }
    if response.status_code == 429:
        return {
            "ok": False,
            "error": "Adzuna API rate limit exceeded (HTTP 429).",
            "count": 0,
            "results": [],
        }
    if response.status_code >= 400:
        return {
            "ok": False,
            "error": f"Adzuna API returned HTTP {response.status_code}.",
            "count": 0,
            "results": [],
        }

    try:
        payload = response.json()
    except ValueError:
        return {
            "ok": False,
            "error": "Adzuna API returned invalid JSON.",
            "count": 0,
            "results": [],
        }

    raw_results = payload.get("results", [])
    normalized = [_normalize_posting(item, country=country_code) for item in raw_results if isinstance(item, dict)]
    return {
        "ok": True,
        "error": None,
        "count": len(normalized),
        "total_available": payload.get("count", len(normalized)),
        "results": normalized,
    }
