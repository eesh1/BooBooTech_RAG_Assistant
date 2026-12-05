import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.observability import log_request


class LogRequestTests(unittest.TestCase):
    def test_appends_json_lines_and_creates_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "logs" / "requests.jsonl"
            with patch("src.observability.LOG_FILE", log_path):
                log_request(
                    {
                        "request_id": "first",
                        "status": "not_found_retrieval",
                    }
                )
                log_request(
                    {"request_id": "second", "status": "not_found_llm"}
                )

            lines = log_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 2)
        self.assertEqual(
            [json.loads(line)["request_id"] for line in lines],
            ["first", "second"],
        )
        self.assertEqual(
            [json.loads(line)["status"] for line in lines],
            ["not_found_retrieval", "not_found_llm"],
        )

    def test_redacts_environment_api_key(self) -> None:
        secret = "sensitive-test-key"
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "requests.jsonl"
            with (
                patch("src.observability.LOG_FILE", log_path),
                patch.dict("os.environ", {"GROQ_API_KEY": secret}),
            ):
                log_request({"answer": f"Contains {secret}"})

            logged_text = log_path.read_text(encoding="utf-8")

        self.assertNotIn(secret, logged_text)
        self.assertIn("[REDACTED]", logged_text)

    def test_rejects_obsolete_not_found_status(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported request status"):
            log_request({"status": "not_found"})


if __name__ == "__main__":
    unittest.main()
