import math
import os
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import sleep

import requests
from dotenv import load_dotenv

from src.prompts import REWRITE_PROMPT


load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
_RETRY_DELAYS = (2, 5, 10)


def _retry_after_delay(retry_after: object, fallback: int) -> float:
    if retry_after is None:
        return float(fallback)

    try:
        delay = float(retry_after)
        if math.isfinite(delay):
            return max(delay, 0)
    except (TypeError, ValueError):
        pass

    if not isinstance(retry_after, str):
        return float(fallback)
    try:
        retry_at = parsedate_to_datetime(retry_after)
    except (TypeError, ValueError, OverflowError):
        return float(fallback)
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(
        (retry_at - datetime.now(timezone.utc)).total_seconds(),
        0,
    )


def call_llm_with_usage(
    system_prompt: str, user_prompt: str
) -> tuple[str, dict[str, int] | None]:
    """Send prompts to Groq and return reply text with token usage."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from the environment or .env file.")

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 1500,
        "reasoning_effort": "low",
    }
    for retry_number in range(len(_RETRY_DELAYS) + 1):
        try:
            response = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=30,
            )
        except requests.RequestException:
            raise RuntimeError(
                "Groq API request failed due to a network error."
            ) from None

        if (
            response.status_code not in {429, 503}
            or retry_number == len(_RETRY_DELAYS)
        ):
            break
        retry_after = response.headers.get("Retry-After")
        sleep(_retry_after_delay(retry_after, _RETRY_DELAYS[retry_number]))

    if response.status_code != 200:
        response_body = response.text[:200]
        if api_key in response_body:
            response_body = response_body.replace(api_key, "[REDACTED]")
        response_body = re.sub(
            r"(?is)(?:request\s+)?headers?\s*[:=]\s*.*",
            "[REDACTED HEADERS]",
            response_body,
        )
        raise RuntimeError(
            f"Groq API returned HTTP {response.status_code}: {response_body}"
        )

    try:
        response_data = response.json()
    except ValueError:
        raise RuntimeError("Groq API returned an invalid response.") from None
    try:
        reply = response_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The model returned no answer.") from None
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("The model returned no answer.")

    usage_data = response_data.get("usage")
    usage = None
    if isinstance(usage_data, dict):
        token_usage = {
            key: value
            for key, value in usage_data.items()
            if isinstance(key, str)
            and key.endswith("_tokens")
            and isinstance(value, int)
            and not isinstance(value, bool)
        }
        if token_usage:
            usage = token_usage
    return reply, usage


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Send prompts to Groq and return the assistant's reply text."""
    reply, _ = call_llm_with_usage(system_prompt, user_prompt)
    return reply


def rewrite_query(question: str) -> str:
    """Rewrite a question for retrieval, falling back to the original."""
    try:
        rewritten_question = call_llm(REWRITE_PROMPT, question).strip()
    except Exception:
        return question
    return rewritten_question or question
