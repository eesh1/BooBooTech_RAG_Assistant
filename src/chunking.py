import re


def chunk_records(
    records: list[dict[str, str]],
    max_words: int = 150,
    overlap_words: int = 30,
) -> list[dict[str, str]]:
    """Split long records into sentence-aware chunks with word overlap.

    Sentences are kept together when they fit; a sentence longer than the
    limit is split at word boundaries. Each following chunk begins with the
    requested number of words from the preceding chunk (capped below
    ``max_words`` so each chunk can make progress). Empty records are skipped
    so the result never contains an empty chunk.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    if overlap_words < 0:
        raise ValueError("overlap_words must be non-negative")
    overlap = min(overlap_words, max_words - 1)

    chunks = []
    for record in records:
        text = record["text"].strip()
        if not text:
            continue

        words = text.split()
        if len(words) <= max_words:
            chunk_texts = [" ".join(words)]
        else:
            sentences = re.split(r"(?<=[.!?])\s+", text)
            chunk_words = []
            chunk_texts = []
            overlap_only = False

            def finish_chunk() -> None:
                nonlocal chunk_words, overlap_only
                chunk_texts.append(" ".join(chunk_words))
                chunk_words = chunk_words[-overlap:] if overlap else []
                overlap_only = bool(chunk_words)

            for sentence in sentences:
                remaining = sentence.split()
                while remaining:
                    available = max_words - len(chunk_words)
                    if len(remaining) <= available:
                        chunk_words.extend(remaining)
                        overlap_only = False
                        break

                    if chunk_words and not overlap_only:
                        finish_chunk()
                        continue

                    chunk_words.extend(remaining[:available])
                    remaining = remaining[available:]
                    overlap_only = False
                    if remaining:
                        finish_chunk()

            if chunk_words:
                chunk_texts.append(" ".join(chunk_words))

        for chunk_number, chunk_text in enumerate(chunk_texts, start=1):
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "source": record["source"],
                        "location": record["location"],
                        "chunk_id": (
                            f"{record['source']}::{record['location']}::"
                            f"{chunk_number}"
                        ),
                    }
                )

    return chunks
