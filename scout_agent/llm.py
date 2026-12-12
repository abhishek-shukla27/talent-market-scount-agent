"""LLM client configuration and rate-limit-safe invocation helpers."""

import os
import re
import time
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_groq import ChatGroq

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def get_llm(temperature: float = 0.0) -> ChatGroq:
    """Return a configured ChatGroq model instance.

    Loads environment variables from .env (if present) and raises a clear error
    when GROQ_API_KEY is missing, without ever printing key values.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add GROQ_API_KEY=... to your .env file before running."
        )

    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    return ChatGroq(model=model_name, temperature=temperature, api_key=api_key)


def _extract_retry_delay(exc: Exception, default_delay: float) -> float:
    """Parse a retry-after wait duration in seconds from an exception message if present."""
    text = str(exc)
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)", text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "ms":
            return max(0.5, val / 1000.0 + 0.25)
        if unit == "m":
            return min(60.0, val * 60.0 + 0.5)
        return min(60.0, val + 0.5)
    return default_delay


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for rate-limit (429), transient server/network, or structured-output parse errors."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    retryable_names = (
        "ratelimiterror",
        "apiconnectionerror",
        "apitimeouterror",
        "internalservererror",
        "outputparserexception",
        "validationerror",
    )
    if any(r in name for r in retryable_names):
        return True
    return any(tok in msg for tok in ("429", "rate limit", "too many requests", "timed out", "503", "502"))


def invoke_with_retry(
    runnable: Any,
    messages: Any,
    *,
    max_retries: int = 4,
    base_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Invoke a LangChain runnable with exponential backoff on Groq rate limits and transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - intentional catch for API & parser retries
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            delay = _extract_retry_delay(exc, base_delay * (2**attempt))
            sleep_fn(delay)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("invoke_with_retry exhausted without result")
