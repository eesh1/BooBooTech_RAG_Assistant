import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.evaluate import (
    DEFAULT_RUNS_PER_ITEM,
    DEFAULT_EVAL_SET_PATH,
    main,
    parse_arguments,
    positive_int,
    results_path_for,
)


class EvaluateCliTests(unittest.TestCase):
    def test_defaults_to_eval_set(self) -> None:
        with patch.object(sys, "argv", ["evaluate.py"]):
            arguments = parse_arguments()

        self.assertEqual(arguments.eval_file, DEFAULT_EVAL_SET_PATH)
        self.assertEqual(arguments.runs, DEFAULT_RUNS_PER_ITEM)

    def test_accepts_input_path_and_derives_results_path(self) -> None:
        eval_path = Path("tests") / "eval_fresh.json"
        with patch.object(sys, "argv", ["evaluate.py", str(eval_path)]):
            arguments = parse_arguments()

        self.assertEqual(arguments.eval_file, eval_path)
        self.assertEqual(
            results_path_for(arguments.eval_file),
            Path("tests") / "eval_fresh_results.json",
        )

    def test_accepts_runs_argument(self) -> None:
        with patch.object(
            sys, "argv", ["evaluate.py", "--runs", "5", "tests/eval.json"]
        ):
            arguments = parse_arguments()

        self.assertEqual(arguments.runs, 5)

    def test_accepts_multiple_ids(self) -> None:
        with patch.object(
            sys, "argv", ["evaluate.py", "--ids", "25", "26"]
        ):
            arguments = parse_arguments()

        self.assertEqual(arguments.ids, [25, 26])

    def test_runs_must_be_positive(self) -> None:
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    positive_int(value)

    def test_ids_limit_evaluated_items_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            eval_path = Path(temp_dir) / "eval.json"
            eval_path.write_text(
                json.dumps(
                    [
                        {"id": 25, "type": "refuse", "question": "first"},
                        {"id": 26, "type": "refuse", "question": "second"},
                        {"id": 27, "type": "refuse", "question": "third"},
                    ]
                ),
                encoding="utf-8",
            )
            output = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "evaluate.py",
                        str(eval_path),
                        "--runs",
                        "1",
                        "--ids",
                        "25",
                        "26",
                    ],
                ),
                patch("tests.evaluate.sleep"),
                patch(
                    "tests.evaluate.answer_question",
                    return_value={
                        "answer": "I couldn't find that.",
                        "sources": [],
                    },
                ) as answer_question,
                contextlib.redirect_stdout(output),
            ):
                main()

            results = json.loads(
                results_path_for(eval_path).read_text(encoding="utf-8")
            )

        self.assertEqual([item["id"] for item in results["items"]], [25, 26])
        self.assertEqual(answer_question.call_count, 2)
        self.assertIn("QUESTION", output.getvalue())
        self.assertIn("first", output.getvalue())
        self.assertIn("second", output.getvalue())
        self.assertNotIn("third", output.getvalue())
        self.assertIn("Overall pass rate: 100.0% (2/2)", output.getvalue())

    def test_keywords_any_is_optional_and_case_insensitive(self) -> None:
        items = [
            {
                "id": 1,
                "type": "answer",
                "question": "both conditions",
                "expected_source": "policy.pdf",
                "keywords": ["required"],
                "keywords_any": ["option one", "option two"],
            },
            {
                "id": 2,
                "type": "answer",
                "question": "missing any keyword",
                "expected_source": "policy.pdf",
                "keywords": ["required"],
                "keywords_any": ["option one", "option two"],
            },
            {
                "id": 3,
                "type": "answer",
                "question": "any keyword without required keywords",
                "expected_source": "policy.pdf",
                "keywords_any": ["option one", "option two"],
            },
            {
                "id": 4,
                "type": "answer",
                "question": "no keyword constraints",
                "expected_source": "policy.pdf",
            },
        ]
        answers = [
            "REQUIRED OPTION TWO",
            "required only",
            "OPTION ONE",
            "anything",
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            eval_path = Path(temp_dir) / "eval.json"
            eval_path.write_text(json.dumps(items), encoding="utf-8")
            with (
                patch.object(
                    sys,
                    "argv",
                    ["evaluate.py", str(eval_path), "--runs", "1"],
                ),
                patch("tests.evaluate.sleep"),
                patch(
                    "tests.evaluate.retrieve",
                    return_value={"chunks": [{"source": "policy.pdf"}]},
                ),
                patch(
                    "tests.evaluate.answer_question",
                    side_effect=[
                        {"answer": answer, "sources": [{"source": "policy.pdf"}]}
                        for answer in answers
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()

            results = json.loads(
                results_path_for(eval_path).read_text(encoding="utf-8")
            )

        self.assertEqual(
            [item["runs"][0]["status"] for item in results["items"]],
            ["PASS", "FAIL", "PASS", "PASS"],
        )

    def _run_eval_with_mocks(self, retrieve_effect, answer_effect):
        with tempfile.TemporaryDirectory() as temp_dir:
            eval_path = Path(temp_dir) / "eval.json"
            eval_path.write_text(
                json.dumps(
                    [
                        {
                            "id": 1,
                            "type": "answer",
                            "question": "Where is the policy?",
                            "expected_source": "policy.pdf",
                            "keywords": ["confirmed"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with (
                patch.object(
                    sys,
                    "argv",
                    ["evaluate.py", str(eval_path), "--runs", "2"],
                ),
                patch("tests.evaluate.sleep"),
                patch("tests.evaluate.retrieve", side_effect=retrieve_effect) as retrieve,
                patch(
                    "tests.evaluate.answer_question",
                    side_effect=answer_effect,
                ) as answer_question,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            results = json.loads(
                results_path_for(eval_path).read_text(encoding="utf-8")
            )
        return results, retrieve, answer_question

    def test_retrieval_exception_is_recorded_and_next_run_continues(self) -> None:
        results, _, answer_question = self._run_eval_with_mocks(
            [
                RuntimeError("retrieval broke"),
                {"chunks": [{"source": "policy.pdf"}]},
            ],
            [{"answer": "confirmed", "sources": [{"source": "policy.pdf"}]}],
        )

        runs = results["items"][0]["runs"]
        self.assertEqual([run["status"] for run in runs], ["ERROR", "PASS"])
        self.assertEqual(runs[0]["error_message"], "RuntimeError: retrieval broke")
        self.assertEqual(results["metrics"]["error_runs"], 1)
        answer_question.assert_called_once()

    def test_answer_exception_is_recorded_and_next_run_continues(self) -> None:
        results, retrieve, answer_question = self._run_eval_with_mocks(
            [
                {"chunks": [{"source": "policy.pdf"}]},
                {"chunks": [{"source": "policy.pdf"}]},
            ],
            [
                RuntimeError("answer broke"),
                {"answer": "confirmed", "sources": [{"source": "policy.pdf"}]},
            ],
        )

        runs = results["items"][0]["runs"]
        self.assertEqual([run["status"] for run in runs], ["ERROR", "PASS"])
        self.assertEqual(runs[0]["error_message"], "RuntimeError: answer broke")
        self.assertEqual(results["metrics"]["error_runs"], 1)
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(answer_question.call_count, 2)


if __name__ == "__main__":
    unittest.main()
