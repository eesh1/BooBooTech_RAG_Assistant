import unittest

from src.prompts import build_user_prompt


class BuildUserPromptTests(unittest.TestCase):
    def test_formats_numbered_passages_before_question(self) -> None:
        chunks = [
            {"text": "First passage.", "source": "policy.pdf", "location": "p1"},
            {
                "text": "Second passage.",
                "source": "guide.docx",
                "location": "Overview",
            },
        ]

        self.assertEqual(
            build_user_prompt("What is the policy?", chunks),
            (
                "Context passages:\n"
                "[1] (source: policy.pdf, p1) First passage.\n"
                "[2] (source: guide.docx, Overview) Second passage.\n\n"
                "Question: What is the policy?"
            ),
        )

    def test_formats_question_with_no_passages(self) -> None:
        self.assertEqual(
            build_user_prompt("What is the policy?", []),
            "Context passages:\n\nQuestion: What is the policy?",
        )

if __name__ == "__main__":
    unittest.main()
