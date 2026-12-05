import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from docx import Document

from src.ingest import clean_text, load_all, load_csv, load_docx, load_pdf


class CleanTextTests(unittest.TestCase):
    def test_normalizes_whitespace_and_removes_page_markers_without_deleting_hyphens(
        self,
    ) -> None:
        text = (
            "  This is   inter-\n national and policy-based.\n\n 42 "
            "\n pAgE 2 of 10 \n End.  "
        )

        self.assertEqual(
            clean_text(text),
            "This is inter- national and policy-based. 42 End.",
        )


class LoadCsvTests(unittest.TestCase):
    def test_formats_rows_and_skips_missing_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "employees.csv"
            path.write_text(
                "id,name,department\n5,X,Engineering\n6,,Support\n",
                encoding="utf-8",
            )

            result = load_csv(path)

        self.assertEqual(
            result,
            [
                {
                    "text": "id: 5; name: X; department: Engineering",
                    "source": "employees.csv",
                    "location": "row 1",
                },
                {
                    "text": "id: 6; department: Support",
                    "source": "employees.csv",
                    "location": "row 2",
                },
            ],
        )


class LoadAllTests(unittest.TestCase):
    def test_dispatches_cleans_filters_and_counts_records_per_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            for name in ("a.pdf", "b.docx", "c.csv", "ignored.txt"):
                (folder / name).touch()

            with (
                patch("src.ingest.load_pdf") as load_pdf_mock,
                patch("src.ingest.load_docx") as load_docx_mock,
                patch("src.ingest.load_csv") as load_csv_mock,
            ):
                load_pdf_mock.return_value = [
                    {
                        "text": " A sufficiently long PDF\n record. ",
                        "source": "a.pdf",
                        "location": "page 1",
                    },
                    {"text": "short", "source": "a.pdf", "location": "page 2"},
                ]
                load_docx_mock.return_value = [
                    {
                        "text": "A sufficiently long DOCX section.",
                        "source": "b.docx",
                        "location": "Heading",
                    }
                ]
                load_csv_mock.return_value = [
                    {
                        "text": "abcdefghijklmnopqrst",
                        "source": "c.csv",
                        "location": "row 1",
                    }
                ]
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    records = load_all(folder)

        self.assertEqual(
            [record["text"] for record in records],
            [
                "A sufficiently long PDF record.",
                "A sufficiently long DOCX section.",
                "abcdefghijklmnopqrst",
            ],
        )
        self.assertEqual(
            output.getvalue().splitlines(),
            ["a.pdf: 1 record", "b.docx: 1 record", "c.csv: 1 record"],
        )
        load_pdf_mock.assert_called_once_with(folder / "a.pdf")
        load_docx_mock.assert_called_once_with(folder / "b.docx")
        load_csv_mock.assert_called_once_with(folder / "c.csv")


class LoadDocxTests(unittest.TestCase):
    def test_groups_non_empty_paragraphs_under_headings(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "guide.docx"
            document = Document()
            document.add_heading("Overview", level=1)
            document.add_paragraph("First paragraph.")
            document.add_paragraph("   ")
            document.add_paragraph("Second paragraph.")
            document.add_paragraph("1. This stays body text.")
            document.add_heading("Empty section", level=2)
            document.add_heading("Details", level=2)
            document.add_paragraph("Details paragraph.")
            document.save(path)

            result = load_docx(path)

        self.assertEqual(
            result,
            [
                {
                    "text": (
                        "First paragraph.\nSecond paragraph."
                        "\n1. This stays body text."
                    ),
                    "source": "guide.docx",
                    "location": "Overview",
                },
                {
                    "text": "Details paragraph.",
                    "source": "guide.docx",
                    "location": "Details",
                },
            ],
        )

    def test_falls_back_to_numbered_and_uppercase_headings(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "guide.docx"
            document = Document()
            document.add_paragraph("1. PURPOSE")
            document.add_paragraph("Purpose details.")
            document.add_paragraph("2.1 Scope")
            document.add_paragraph("Scope details.")
            document.add_paragraph("ALL CAPS")
            document.add_paragraph("Capitalized heading details.")
            document.add_paragraph("A" * 80)
            document.save(path)

            result = load_docx(path)

        self.assertEqual(
            result,
            [
                {
                    "text": "Purpose details.",
                    "source": "guide.docx",
                    "location": "1. PURPOSE",
                },
                {
                    "text": "Scope details.",
                    "source": "guide.docx",
                    "location": "2.1 Scope",
                },
                {
                    "text": "Capitalized heading details.\n" + "A" * 80,
                    "source": "guide.docx",
                    "location": "ALL CAPS",
                },
            ],
        )


class LoadPdfTests(unittest.TestCase):
    @patch("src.ingest.PdfReader")
    def test_returns_non_empty_pages_with_source_and_page_location(
        self, pdf_reader: Mock
    ) -> None:
        pages = [Mock() for _ in range(4)]
        pages[0].extract_text.return_value = "First page"
        pages[1].extract_text.return_value = " \n "
        pages[2].extract_text.return_value = None
        pages[3].extract_text.return_value = "Fourth page"
        pdf_reader.return_value.pages = pages
        path = Path("documents") / "report.pdf"

        result = load_pdf(path)

        self.assertEqual(
            result,
            [
                {
                    "text": "First page",
                    "source": "report.pdf",
                    "location": "page 1",
                },
                {
                    "text": "Fourth page",
                    "source": "report.pdf",
                    "location": "page 4",
                },
            ],
        )
        pdf_reader.assert_called_once_with(path)


if __name__ == "__main__":
    unittest.main()
