import unittest

from src.chunking import chunk_records


class ChunkRecordsTests(unittest.TestCase):
    def test_keeps_short_record_and_adds_chunk_id(self) -> None:
        record = {"text": "A short record.", "source": "guide.pdf", "location": "p1"}

        self.assertEqual(
            chunk_records([record], max_words=4),
            [
                {
                    "text": "A short record.",
                    "source": "guide.pdf",
                    "location": "p1",
                    "chunk_id": "guide.pdf::p1::1",
                }
            ],
        )

    def test_splits_on_sentence_boundaries_and_overlaps_words(self) -> None:
        record = {
            "text": "One two. Three four. Five six.",
            "source": "guide.pdf",
            "location": "p1",
        }

        chunks = chunk_records([record], max_words=4, overlap_words=2)

        self.assertEqual(
            [chunk["text"] for chunk in chunks],
            ["One two. Three four.", "Three four. Five six."],
        )
        self.assertEqual(
            [chunk["chunk_id"] for chunk in chunks],
            ["guide.pdf::p1::1", "guide.pdf::p1::2"],
        )

    def test_splits_a_sentence_longer_than_the_limit(self) -> None:
        record = {
            "text": "one two three four five six seven",
            "source": "guide.pdf",
            "location": "p1",
        }

        chunks = chunk_records([record], max_words=4, overlap_words=1)

        self.assertEqual(
            [chunk["text"] for chunk in chunks],
            ["one two three four", "four five six seven"],
        )

    def test_skips_empty_text(self) -> None:
        record = {"text": "  ", "source": "guide.pdf", "location": "p1"}

        self.assertEqual(chunk_records([record]), [])


if __name__ == "__main__":
    unittest.main()
