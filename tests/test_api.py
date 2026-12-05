import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_returns_ok(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    @patch("src.api.answer_question")
    def test_ask_returns_answer_sources_and_latency(self, answer_question) -> None:
        answer_question.return_value = {
            "answer": "A grounded answer.",
            "sources": [{"source": "policy.pdf", "location": "p1"}],
            "debug": {
                "search_query": "policy",
                "raw_reply": "A grounded answer. [1]",
                "verify_failed_reason": "",
            },
        }

        response = self.client.post("/ask", json={"question": "What is the policy?"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "A grounded answer.")
        self.assertEqual(
            body["sources"],
            [{"source": "policy.pdf", "location": "p1"}],
        )
        self.assertNotIn("debug", body)
        self.assertIsInstance(body["latency_ms"], (int, float))
        answer_question.assert_called_once_with("What is the policy?")

    @patch("src.api.answer_question", side_effect=RuntimeError("secret API key"))
    def test_ask_hides_unexpected_exception_details(self, answer_question) -> None:
        response = self.client.post("/ask", json={"question": "A question"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "An unexpected error occurred."})
        self.assertNotIn("secret API key", response.text)


if __name__ == "__main__":
    unittest.main()
