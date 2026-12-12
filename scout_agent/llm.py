"""LLM client configuration for the Talent Market Scout Agent."""

import os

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
