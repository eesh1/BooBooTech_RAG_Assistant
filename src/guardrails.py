import re


_PII_PATTERNS = (
    (
        "EMAIL",
        re.compile(
            r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
            r"(?![\w.-])"
        ),
    ),
    (
        "AADHAAR",
        re.compile(
            r"(?<![0-9])(?:[0-9]{12}|[0-9]{4} [0-9]{4} [0-9]{4})(?![0-9])"
        ),
    ),
    (
        "PHONE",
        re.compile(r"(?<![0-9])(?:\+91[ -]?|0)?[6-9][0-9]{4}[ -]?[0-9]{5}(?![0-9])"),
    ),
    (
        "PAN",
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])"),
    ),
)


def validate_question(
    question: str, max_chars: int = 500
) -> tuple[bool, str]:
    """Trim a question and reject empty or overlong input."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return False, "Please enter a question."
    if len(cleaned_question) > max_chars:
        return False, "Question is too long. Please keep it under 500 characters."
    return True, cleaned_question


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Mask email, Aadhaar, phone, and PAN values and report found types."""
    types_found = []
    for pii_type, pattern in _PII_PATTERNS:
        text, count = pattern.subn(f"[{pii_type}]", text)
        if count:
            types_found.append(pii_type)
    return text, types_found
