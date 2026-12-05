import unittest
from unittest.mock import Mock, patch

from src.answer import answer_question, normalize_text


class NormalizeTextTests(unittest.TestCase):
    def test_normalizes_decorative_citation_brackets(self) -> None:
        self.assertEqual(normalize_text("【1】 〔2〕"), "[1] [2]")

    def test_normalizes_citation_details_lists_and_adjacent_duplicates(
        self,
    ) -> None:
        self.assertEqual(
            normalize_text(
                "【2†L1-L4】 〔1†L1-L4〕 [2†L1-L4] [1, 2] [1,2] [2][2]"
            ),
            "[2] [1] [2] [1][2] [1][2] [2]",
        )


class AnswerQuestionTests(unittest.TestCase):
    @patch(
        "src.answer.call_llm_with_usage",
        return_value=("The policy allows 5 days 【1】.", None),
    )
    @patch("src.answer.retrieve")
    def test_normalizes_reply_before_citation_and_number_checks(
        self, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "leave_policy.pdf",
                    "location": "p1",
                }
            ],
        }

        result = answer_question("How many days?")

        self.assertEqual(result["answer"], "The policy allows 5 days [1].")
        self.assertEqual(
            result["sources"],
            [{"source": "leave_policy.pdf", "location": "p1"}],
        )
        self.assertEqual(
            result["debug"],
            {
                "search_query": "leave allowance",
                "raw_reply": "The policy allows 5 days 【1】.",
                "verify_failed_reason": "",
                "error": "",
            },
        )

    @patch("src.answer.retrieve")
    @patch("src.answer.call_llm_with_usage")
    @patch("builtins.print")
    @patch("src.answer.log_request")
    def test_records_and_prints_sanitized_llm_error(
        self,
        log_request: Mock,
        print_error: Mock,
        call_llm: Mock,
        retrieve: Mock,
    ) -> None:
        secret = "sensitive-test-key"
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }
        call_llm.side_effect = RuntimeError(
            f"failed with {secret}; headers={{'Authorization': 'Bearer {secret}'}}"
        )

        with patch.dict("os.environ", {"GROQ_API_KEY": secret}):
            result = answer_question("How many days?")

        self.assertIn("RuntimeError", result["debug"]["error"])
        self.assertIn("failed with [REDACTED]", result["debug"]["error"])
        self.assertNotIn(secret, result["debug"]["error"])
        self.assertNotIn(secret, print_error.call_args.args[0])
        self.assertNotIn(secret, str(log_request.call_args.args[0]))

    @patch("src.answer.call_llm_with_usage")
    @patch("src.answer.retrieve")
    def test_records_reason_when_reply_has_no_citations(
        self, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }
        call_llm.return_value = ("The policy allows 5 days.", None)

        result = answer_question("How many days?")

        self.assertEqual(result["debug"]["verify_failed_reason"], "no_citations")
        self.assertEqual(result["debug"]["search_query"], "leave allowance")
        self.assertEqual(result["debug"]["raw_reply"], "The policy allows 5 days.")
        self.assertEqual(call_llm.call_count, 2)

    @patch(
        "src.answer.call_llm_with_usage",
        return_value=("The policy allows 5 days [2].", None),
    )
    @patch("src.answer.retrieve")
    def test_records_reason_when_citation_is_out_of_range(
        self, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }

        result = answer_question("How many days?")

        self.assertEqual(
            result["debug"]["verify_failed_reason"], "citation_out_of_range"
        )
        self.assertEqual(call_llm.call_count, 2)

    @patch(
        "src.answer.call_llm_with_usage",
        side_effect=[
            ("The policy allows 5 days.", None),
            ("The policy allows 5 days [1].", None),
        ],
    )
    @patch("src.answer.retrieve")
    def test_retries_when_first_reply_has_no_citations(
        self, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }

        result = answer_question("How many days?")

        self.assertEqual(result["answer"], "The policy allows 5 days [1].")
        self.assertEqual(result["debug"]["verify_failed_reason"], "")
        self.assertEqual(result["debug"]["raw_reply"], "The policy allows 5 days [1].")
        self.assertEqual(call_llm.call_count, 2)

    @patch(
        "src.answer.call_llm_with_usage",
        return_value=("The policy allows 6 days [1].", None),
    )
    @patch("src.answer.retrieve")
    def test_records_reason_when_number_is_not_grounded(
        self, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }

        result = answer_question("How many days?")

        self.assertEqual(
            result["debug"]["verify_failed_reason"], "number_not_grounded"
        )
        call_llm.assert_called_once()

    @patch(
        "src.answer.call_llm_with_usage",
        return_value=("I couldn't find this in the company documents.", None),
    )
    @patch("src.answer.retrieve")
    @patch("src.answer.log_request")
    def test_does_not_retry_no_answer_reply(
        self, log_request: Mock, retrieve: Mock, call_llm: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "How many days?",
            "search_query": "leave allowance",
            "chunks": [
                {
                    "text": "The policy allows 5 days.",
                    "source": "policy.pdf",
                    "location": "p1",
                }
            ],
        }

        result = answer_question("How many days?")

        self.assertEqual(
            result["answer"], "I couldn't find this in the company documents."
        )
        call_llm.assert_called_once()
        self.assertEqual(
            log_request.call_args.args[0]["status"], "not_found_llm"
        )

    @patch("src.answer.log_request")
    @patch("src.answer.call_llm_with_usage")
    @patch("src.answer.retrieve")
    def test_retrieval_not_found_skips_llm_and_logs_distinct_status(
        self, retrieve: Mock, call_llm: Mock, log_request: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "not_found_retrieval",
            "message": "I couldn't find this in the company documents.",
            "question": "masked question",
            "search_query": "rewritten query",
        }

        result = answer_question("question")

        self.assertEqual(
            result["answer"], "I couldn't find this in the company documents."
        )
        call_llm.assert_not_called()
        self.assertEqual(
            log_request.call_args.args[0]["status"],
            "not_found_retrieval",
        )

    @patch("src.answer.log_request")
    @patch(
        "src.answer.call_llm_with_usage",
        return_value=("The policy applies [1].", {"prompt_tokens": 12}),
    )
    @patch("src.answer.retrieve")
    def test_logs_masked_question_usage_and_answer(
        self, retrieve: Mock, call_llm: Mock, log_request: Mock
    ) -> None:
        retrieve.return_value = {
            "status": "ok",
            "question": "Contact [EMAIL] about the policy",
            "search_query": "policy contact",
            "chunks": [
                {
                    "text": "The policy applies.",
                    "source": "policy.pdf",
                    "location": "p1",
                    "similarity": 0.82,
                    "rerank_score": 0.91,
                }
            ],
        }

        answer_question("Contact person@example.com about the policy")

        record = log_request.call_args.args[0]
        self.assertEqual(
            record["masked_question"], "Contact [EMAIL] about the policy"
        )
        self.assertNotIn("person@example.com", str(record))
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(record["top_similarity"], 0.82)
        self.assertEqual(record["token_usage"], {"prompt_tokens": 12})
        self.assertEqual(
            record["retrieved_sources"],
            [
                {
                    "source": "policy.pdf",
                    "location": "p1",
                    "rerank_score": 0.91,
                }
            ],
        )

    @patch("src.answer.log_request")
    @patch("src.answer.retrieve", side_effect=RuntimeError("retrieval failed"))
    def test_logs_error_when_retrieval_raises(
        self, retrieve: Mock, log_request: Mock
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "retrieval failed"):
            answer_question("Do not log this question")

        record = log_request.call_args.args[0]
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["masked_question"], "")
        self.assertNotIn("Do not log this question", str(record))
        self.assertIn("retrieval failed", record["error_message"])


if __name__ == "__main__":
    unittest.main()
