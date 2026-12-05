import re
from pathlib import Path

from docx import Document
import pandas as pd
from pypdf import PdfReader


NUMBERED_HEADING_PATTERN = re.compile(r"^(?=\d+\.)\d+(?:\.\d+)*\.?\s+\S")


def clean_text(text: str) -> str:
    """Remove explicit page markers and normalize whitespace."""
    text = re.sub(
        r"\bPage\s+\d+\s+of\s+\d+\b", "", text, flags=re.IGNORECASE
    )
    return re.sub(r"\s+", " ", text).strip()


def load_csv(path: str | Path) -> list[dict[str, str]]:
    """Convert each CSV row into a text record."""
    dataframe = pd.read_csv(path)
    source = Path(path).name
    records = []

    for row_number, values in enumerate(
        dataframe.itertuples(index=False, name=None), start=1
    ):
        fields = [
            f"{column}: {value}"
            for column, value in zip(dataframe.columns, values)
            if not pd.isna(value)
        ]
        records.append(
            {
                "text": "; ".join(fields),
                "source": source,
                "location": f"row {row_number}",
            }
        )

    return records


def load_docx(path: str | Path) -> list[dict[str, str]]:
    """Extract non-empty paragraphs grouped by heading."""
    document = Document(path)
    source = Path(path).name
    paragraphs = [
        (paragraph.text.strip(), paragraph.style.name.startswith("Heading"))
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]
    has_heading_styles = any(is_heading for _, is_heading in paragraphs)
    sections = []
    current_heading = ""
    current_paragraphs = []

    for text, has_heading_style in paragraphs:
        is_heading = has_heading_style
        if not has_heading_styles:
            is_heading = len(text) < 80 and (
                bool(NUMBERED_HEADING_PATTERN.match(text)) or text.isupper()
            )

        if is_heading:
            if current_paragraphs:
                sections.append((current_heading, current_paragraphs))
            current_heading = text
            current_paragraphs = []
        else:
            current_paragraphs.append(text)

    if current_paragraphs:
        sections.append((current_heading, current_paragraphs))

    return [
        {
            "text": "\n".join(paragraphs),
            "source": source,
            "location": heading,
        }
        for heading, paragraphs in sections
    ]


def load_pdf(path: str | Path) -> list[dict[str, str]]:
    """Extract non-empty text from each PDF page."""
    source = Path(path).name
    reader = PdfReader(path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append(
                {
                    "text": text,
                    "source": source,
                    "location": f"page {page_number}",
                }
            )

    return pages


def load_all(folder: str | Path = "data/raw") -> list[dict[str, str]]:
    """Load, clean, and combine records from supported files in a folder."""
    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".csv": load_csv,
    }
    records = []

    for file_path in sorted(Path(folder).iterdir()):
        if not file_path.is_file():
            continue

        loader = loaders.get(file_path.suffix.lower())
        if loader is None:
            continue

        file_records = []
        for record in loader(file_path):
            text = clean_text(record["text"])
            if len(text) >= 20:
                file_records.append({**record, "text": text})

        count = len(file_records)
        unit = "record" if count == 1 else "records"
        print(f"{file_path.name}: {count} {unit}")
        records.extend(file_records)

    return records
