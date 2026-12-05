import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tests import log_summary


class LogSummaryTests(unittest.TestCase):
    def test_reads_jsonl_and_prints_aggregate_and_recent_failure_details(
        self,
    ) -> None:
        records = [
            {
                "timestamp": f"2026-01-01T00:00:{index:02d}+00:00",
                "request_id": str(index),
                "status": (
                    "ok"
                    if index < 16
                    else "not_found_retrieval"
                    if index == 16
                    else "not_found_llm"
                    if index == 17
                    else "verify_failed"
                ),
                "latency_ms": index + 1,
                "masked_question": f"question {index}",
                "verify_failed_reason": (
                    "no_citations" if index == 19 else ""
                ),
                "token_usage": {"total_tokens": 2},
            }
            for index in range(20)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "requests.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            loaded_records = log_summary.read_records(path)

        output = io.StringIO()
        with redirect_stdout(output):
            log_summary.print_summary(loaded_records)
        summary = output.getvalue()

        self.assertIn("Total requests: 20", summary)
        self.assertIn("ok: 16", summary)
        self.assertIn("not_found_retrieval: 1", summary)
        self.assertIn("not_found_llm: 1", summary)
        self.assertIn("verify_failed: 2", summary)
        self.assertIn("Average latency: 10.50 ms", summary)
        self.assertIn("P95 latency: 19.00 ms", summary)
        self.assertIn("Total tokens: 40", summary)
        self.assertIn("20.00 ms | status=verify_failed | request_id=19", summary)
        self.assertIn("reason=no_citations", summary)

    def test_missing_log_produces_empty_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "missing.jsonl"
            self.assertEqual(log_summary.read_records(path), [])

        output = io.StringIO()
        with patch.object(log_summary, "LOG_FILE", path):
            with redirect_stdout(output):
                log_summary.main()

        self.assertIn("Total requests: 0", output.getvalue())
        self.assertIn("Average latency: n/a", output.getvalue())


if __name__ == "__main__":
    unittest.main()
