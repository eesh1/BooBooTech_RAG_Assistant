import json
import os
from pathlib import Path


LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"
REQUEST_STATUSES = frozenset(
    {
        "ok",
        "not_found_retrieval",
        "not_found_llm",
        "invalid",
        "verify_failed",
        "error",
    }
)


def _redact_api_key(value: object, api_key: str) -> object:
    if isinstance(value, str):
        return value.replace(api_key, "[REDACTED]")
    if isinstance(value, dict):
        return {
            key: _redact_api_key(item, api_key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_api_key(item, api_key) for item in value]
    return value


def log_request(record: dict) -> None:
    """Append one request record as a JSON Lines entry."""
    if "status" in record:
        status = record["status"]
        if not isinstance(status, str) or status not in REQUEST_STATUSES:
            raise ValueError(f"Unsupported request status: {status!r}")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    api_key = os.getenv("GROQ_API_KEY")
    safe_record = (
        _redact_api_key(record, api_key)
        if api_key
        else record
    )
    with LOG_FILE.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
