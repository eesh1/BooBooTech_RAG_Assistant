import re

from src.guardrails import mask_pii, validate_question
from src.llm import rewrite_query
from src.vector_store import rerank, search


MIN_SIMILARITY = 0.37  # chosen from tests/threshold_check.py: off-topic max ~0.33, lowest answerable ~0.40
SEARCH_TOP_K = 8
DEFAULT_RESULT_COUNT = 5


def retrieve(question: str, top_k: int = DEFAULT_RESULT_COUNT) -> dict[str, object]:
    """Validate input, mask PII before search, and reject weak matches."""
    is_valid, validated_question = validate_question(question)
    if not is_valid:
        return {"status": "invalid", "message": validated_question}

    masked_question, types = mask_pii(validated_question)
    search_query = rewrite_query(masked_question)
    original_results = search(masked_question, top_k=SEARCH_TOP_K)
    rewritten_results = search(search_query, top_k=SEARCH_TOP_K)

    merged_results: dict[str, dict[str, str | float]] = {}
    for chunk in [*original_results, *rewritten_results]:
        chunk_id = str(chunk["chunk_id"])
        current = merged_results.get(chunk_id)
        if current is None or float(chunk["similarity"]) > float(
            current["similarity"]
        ):
            merged_results[chunk_id] = chunk

    sorted_results = sorted(
        merged_results.values(),
        key=lambda chunk: float(chunk["similarity"]),
        reverse=True,
    )
    if (
        not sorted_results
        or float(sorted_results[0]["similarity"]) < MIN_SIMILARITY
    ):
        return {
            "status": "not_found_retrieval",
            "message": "I couldn't find this in the company documents.",
            "question": masked_question,
            "search_query": search_query,
        }

    rerank_query = re.sub(
        r"\s+", " ", re.sub(r"\[[A-Z][A-Z0-9_]*\]", " ", masked_question)
    ).strip()
    reranked_results = rerank(
        rerank_query,
        sorted_results[:25],
        top_n=top_k,
    )
    return {
        "status": "ok",
        "question": masked_question,
        "search_query": search_query,
        "pii_found": types,
        "chunks": reranked_results,
    }
