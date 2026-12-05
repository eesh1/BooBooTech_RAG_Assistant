import json
import math
from datetime import datetime, timezone
from pathlib import Path


LOG_FILE = Path(__file__).resolve().parents[1] / "logs" / "requests.jsonl"
KNOWN_STATUSES = (
    "ok",
    "not_found_retrieval",
    "not_found_llm",
    "invalid",
    "verify_failed",
    "error",
)
_MAX_DETAIL_LENGTH = 160


def read_records(path: Path = LOG_FILE) -> list[dict[str, object]]:
    if not path.exists():
        return []

    records = []
    with path.open(encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            records.append(record)
    return records


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _timestamp_key(record: dict[str, object], index: int) -> tuple[float, int]:
    timestamp = record.get("timestamp")
    if isinstance(timestamp, str):
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp(), index
    return float("-inf"), index


def _token_total(records: list[dict[str, object]]) -> int | None:
    total = 0
    found_tokens = False
    for record in records:
        usage = record.get("token_usage")
        if not isinstance(usage, dict):
            continue

        request_total = _number(usage.get("total_tokens"))
        if request_total is not None:
            total += int(request_total)
            found_tokens = True
            continue

        prompt_tokens = _number(
            usage.get("prompt_tokens", usage.get("input_tokens"))
        )
        completion_tokens = _number(
            usage.get("completion_tokens", usage.get("output_tokens"))
        )
        if prompt_tokens is not None or completion_tokens is not None:
            total += int(prompt_tokens or 0) + int(completion_tokens or 0)
            found_tokens = True
    return total if found_tokens else None


def _detail(value: object) -> str:
    text = str(value).replace("\n", " ").strip()
    if len(text) > _MAX_DETAIL_LENGTH:
        return text[: _MAX_DETAIL_LENGTH - 3] + "..."
    return text


def print_summary(records: list[dict[str, object]]) -> None:
    latencies = [
        (latency, index, record)
        for index, record in enumerate(records)
        if (latency := _number(record.get("latency_ms"))) is not None
    ]
    sorted_latencies = sorted(latency for latency, _, _ in latencies)
    average_latency = (
        sum(sorted_latencies) / len(sorted_latencies)
        if sorted_latencies
        else None
    )
    p95_latency = (
        sorted_latencies[math.ceil(0.95 * len(sorted_latencies)) - 1]
        if sorted_latencies
        else None
    )

    status_counts = {status: 0 for status in KNOWN_STATUSES}
    for record in records:
        status = str(record.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1

    print(f"Total requests: {len(records)}")
    print("Counts by status:")
    for status, count in status_counts.items():
        print(f"  {status}: {count}")

    average_text = f"{average_latency:.2f} ms" if average_latency is not None else "n/a"
    p95_text = f"{p95_latency:.2f} ms" if p95_latency is not None else "n/a"
    print(f"Average latency: {average_text}")
    print(f"P95 latency: {p95_text}")

    token_total = _token_total(records)
    print(f"Total tokens: {token_total if token_total is not None else 'n/a'}")

    print("5 slowest requests:")
    slowest = sorted(latencies, key=lambda item: item[0], reverse=True)[:5]
    if not slowest:
        print("  None")
    for latency, _, record in slowest:
        print(
            "  "
            f"{latency:.2f} ms | status={record.get('status', 'unknown')} "
            f"| request_id={record.get('request_id', 'unknown')} "
            f"| question={_detail(record.get('masked_question', ''))}"
        )

    non_ok = [
        (record, index)
        for index, record in enumerate(records)
        if record.get("status") != "ok"
    ]
    recent_non_ok = sorted(
        non_ok,
        key=lambda item: _timestamp_key(item[0], item[1]),
        reverse=True,
    )[:10]
    print("10 most recent non-ok requests:")
    if not recent_non_ok:
        print("  None")
    for record, _ in recent_non_ok:
        reason = (
            record.get("verify_failed_reason")
            or record.get("error_message")
            or record.get("answer")
            or "not recorded"
        )
        print(
            "  "
            f"{record.get('timestamp', 'unknown')} "
            f"| status={record.get('status', 'unknown')} "
            f"| request_id={record.get('request_id', 'unknown')} "
            f"| reason={_detail(reason)}"
        )


def main() -> None:
    if not LOG_FILE.exists():
        print(f"No request log found at {LOG_FILE}")
    print_summary(read_records(LOG_FILE))


if __name__ == "__main__":
    main()
