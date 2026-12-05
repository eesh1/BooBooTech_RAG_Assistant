import unittest
from unittest.mock import Mock, call, patch

import requests

from src.prompts import REWRITE_PROMPT
from src.llm import (
    GROQ_API_URL,
    MODEL_NAME,
    call_llm,
    call_llm_with_usage,
    rewrite_query,
)


class CallLlmTests(unittest.TestCase):
    @patch("src.llm.requests.post")
    def test_sends_chat_completion_request_and_returns_reply(
        self, post: Mock
    ) -> None:
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "Answer"}}]
        }
        post.return_value = response

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            result = call_llm("System", "Question")

        self.assertEqual(result, "Answer")
        post.assert_called_once_with(
            GROQ_API_URL,
            headers={
                "Authorization": "Bearer test-key",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": "System"},
                    {"role": "user", "content": "Question"},
                ],
                "temperature": 0,
                "max_tokens": 1500,
                "reasoning_effort": "low",
            },
            timeout=30,
        )

    @patch("src.llm.requests.post")
    def test_returns_token_usage_when_response_includes_it(
        self, post: Mock
    ) -> None:
        response = Mock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": "Answer"}}],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "total_tokens": 16,
                "api_key": "must not be treated as token usage",
            },
        }
        post.return_value = response

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            result = call_llm_with_usage("System", "Question")

        self.assertEqual(
            result,
            (
                "Answer",
                {
                    "prompt_tokens": 12,
                    "completion_tokens": 4,
                    "total_tokens": 16,
                },
            ),
        )

    @patch("src.llm.requests.post")
    def test_missing_or_empty_reply_raises_clear_error(self, post: Mock) -> None:
        response = Mock(status_code=200)
        post.return_value = response
        empty_reply_bodies = [
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": ""}}]},
            {"choices": [{"message": {"content": "   "}}]},
        ]

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            for body in empty_reply_bodies:
                with self.subTest(body=body):
                    response.json.return_value = body
                    with self.assertRaisesRegex(
                        RuntimeError, "model returned no answer"
                    ):
                        call_llm("System", "Question")

    @patch("src.llm.requests.post")
    def test_missing_key_fails_before_request(self, post: Mock) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is missing"):
                call_llm("System", "Question")

        post.assert_not_called()

    @patch("src.llm.requests.post")
    def test_network_failure_does_not_expose_key(self, post: Mock) -> None:
        secret = "sensitive-test-key"
        post.side_effect = requests.RequestException(f"failed with {secret}")

        with patch.dict("os.environ", {"GROQ_API_KEY": secret}):
            with self.assertRaises(RuntimeError) as error:
                call_llm("System", "Question")

        self.assertIn("network error", str(error.exception))
        self.assertNotIn(secret, str(error.exception))

    @patch("src.llm.requests.post")
    def test_non_200_status_fails_without_exposing_key(self, post: Mock) -> None:
        body = "Access denied: " + ("x" * 220)
        post.return_value = Mock(status_code=401, text=body)
        secret = "sensitive-test-key"

        with patch.dict("os.environ", {"GROQ_API_KEY": secret}):
            with self.assertRaises(RuntimeError) as error:
                call_llm("System", "Question")

        self.assertEqual(
            str(error.exception),
            f"Groq API returned HTTP 401: {body[:200]}",
        )
        self.assertNotIn(secret, str(error.exception))
        post.assert_called_once()

    @patch("src.llm.sleep")
    @patch("src.llm.requests.post")
    def test_retries_rate_limit_using_retry_after_header(
        self, post: Mock, sleep: Mock
    ) -> None:
        retry_response = Mock(
            status_code=429,
            headers={"Retry-After": "7"},
        )
        success_response = Mock(status_code=200)
        success_response.json.return_value = {
            "choices": [{"message": {"content": "Answer"}}]
        }
        post.side_effect = [retry_response, success_response]

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            result = call_llm("System", "Question")

        self.assertEqual(result, "Answer")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(7.0)

    @patch("src.llm.sleep")
    @patch("src.llm.requests.post")
    def test_retries_service_unavailable_three_times_then_raises(
        self, post: Mock, sleep: Mock
    ) -> None:
        post.side_effect = [
            Mock(status_code=503, text="busy", headers={}),
            Mock(status_code=503, text="busy", headers={}),
            Mock(status_code=503, text="busy", headers={}),
            Mock(status_code=503, text="still busy", headers={}),
        ]

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503: still busy"):
                call_llm("System", "Question")

        self.assertEqual(post.call_count, 4)
        self.assertEqual(
            sleep.call_args_list,
            [call(2.0), call(5.0), call(10.0)],
        )

    @patch("src.llm.sleep")
    @patch("src.llm.requests.post")
    def test_does_not_retry_bad_request(self, post: Mock, sleep: Mock) -> None:
        post.return_value = Mock(status_code=400, text="bad request")

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                call_llm("System", "Question")

        post.assert_called_once()
        sleep.assert_not_called()


class RewriteQueryTests(unittest.TestCase):
    @patch("src.llm.sleep")
    @patch("src.llm.requests.post")
    def test_retries_transient_failure_before_rewriting(
        self, post: Mock, sleep: Mock
    ) -> None:
        success_response = Mock(status_code=200)
        success_response.json.return_value = {
            "choices": [{"message": {"content": "leave approval"}}]
        }
        post.side_effect = [
            Mock(status_code=503, text="busy", headers={}),
            success_response,
        ]

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            result = rewrite_query("How do I get leave approved?")

        self.assertEqual(result, "leave approval")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(2.0)

    @patch("src.llm.call_llm", return_value="  leave approval process  ")
    def test_uses_rewrite_prompt_and_strips_reply(self, call_llm: Mock) -> None:
        result = rewrite_query("How do I get leave approved?")

        self.assertEqual(result, "leave approval process")
        call_llm.assert_called_once_with(
            REWRITE_PROMPT,
            "How do I get leave approved?",
        )

    @patch("src.llm.call_llm", return_value="  ")
    def test_returns_original_question_for_empty_reply(self, call_llm: Mock) -> None:
        question = "How do I get leave approved?"

        self.assertEqual(rewrite_query(question), question)

    @patch("src.llm.call_llm", side_effect=RuntimeError("rewrite failed"))
    def test_returns_original_question_when_rewrite_fails(
        self, call_llm: Mock
    ) -> None:
        question = "How do I get leave approved?"

        self.assertEqual(rewrite_query(question), question)


if __name__ == "__main__":
    unittest.main()
