import unittest

from src.guardrails import mask_pii, validate_question


class ValidateQuestionTests(unittest.TestCase):
    def test_strips_and_returns_non_empty_question(self) -> None:
        self.assertEqual(validate_question("  Where is policy?  "), (True, "Where is policy?"))

    def test_rejects_empty_question(self) -> None:
        self.assertEqual(validate_question(" \t\n"), (False, "Please enter a question."))

    def test_accepts_question_at_limit_and_rejects_longer_question(self) -> None:
        self.assertEqual(validate_question("x" * 5, max_chars=5), (True, "x" * 5))
        self.assertEqual(
            validate_question("x" * 6, max_chars=5),
            (False, "Question is too long. Please keep it under 500 characters."),
        )


class MaskPiiTests(unittest.TestCase):
    def test_masks_supported_formats_and_reports_types(self) -> None:
        text = (
            "Email alice@example.com; phone +91 98765-43210 and "
            "09876543210; Aadhaar 1234 5678 9012 and 123456789012; "
            "PAN ABCDE1234F."
        )

        self.assertEqual(
            mask_pii(text),
            (
                "Email [EMAIL]; phone [PHONE] and [PHONE]; Aadhaar "
                "[AADHAAR] and [AADHAAR]; PAN [PAN].",
                ["EMAIL", "AADHAAR", "PHONE", "PAN"],
            ),
        )

    def test_leaves_text_without_pii_unchanged(self) -> None:
        self.assertEqual(mask_pii("No personal data here."), ("No personal data here.", []))


if __name__ == "__main__":
    unittest.main()
