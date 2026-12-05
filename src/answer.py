import os
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from time import perf_counter
from typing import cast
from uuid import uuid4

from src.llm import MODEL_NAME, call_llm_with_usage
from src.observability import log_request
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.retrieval import retrieve


_NO_ANSWER = "I couldn't find this in the company documents."
_UNVERIFIABLE_ANSWER = (
    "I couldn't verify this answer against the company documents."
)
_LLM_ERROR = "Sorry, I couldn't generate an answer right now. Please try again later."
_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")
_CITATION_PATTERN = re.compile(r"\[\d+\]")
_TEXT_TRANSLATION = str.maketrans(
    {
        "\u3010": "[",
        "\u3011": "]",
        "\u202f": " ",
        "\u00a0": " ",
        "\u2009": " ",
        "\u2011": "-",
        "\u2010": "-",
        "\u3014": "[",
        "\u3015": "]",
    }
)


def _safe_error_message(error: Exception) -> str:
    message = str(error)
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?is)(?:request\s+)?headers?\s*[:=]\s*.*",
        "[REDACTED HEADERS]",
        message,
    )
    return re.sub(
        r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)(?:bearer\s+)?"
        r"[^'\"\s,;}]+",
        r"\1[REDACTED]",
        message,
    )


def normalize_text(s: str) -> str:
    """Normalize citation brackets, narrow spaces, and Unicode hyphens."""
    normalized = re.sub(
        r"【\s*(\d+)[^】]*】|〔\s*(\d+)[^〕]*〕",
        lambda match: f"[{match.group(1) or match.group(2)}]",
        s,
    )
    normalized = normalized.translate(_TEXT_TRANSLATION)
    normalized = re.sub(
        r"\[(\d+)\s*,\s*(\d+)\]",
        r"[\1][\2]",
        normalized,
    )
    normalized = re.sub(r"\[(\d+)[^\]]*\]", r"[\1]", normalized)
    return re.sub(r"\[(\d+)\](?:\[\1\])+", r"[\1]", normalized)


def numbers_grounded(
    answer: str, chunks: Sequence[Mapping[str, object]]
) -> bool:
    """Check that each non-citation number in the answer occurs in context."""
    normalized_answer = normalize_text(answer)
    answer_without_citations = _CITATION_PATTERN.sub("", normalized_answer)
    answer_numbers = _NUMBER_PATTERN.findall(answer_without_citations)
    if not answer_numbers:
        return True

    context_text = " ".join(
        normalize_text(str(chunk["text"])) for chunk in chunks
    )
    context_numbers = set(_NUMBER_PATTERN.findall(context_text))
    return all(number in context_numbers for number in answer_numbers)


def answer_question(question: str) -> dict[str, object]:
    """Retrieve context, generate an answer, and verify its citations."""
    started_at = perf_counter()
    record: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": str(uuid4()),
        "masked_question": "",
        "search_query": "",
        "status": "error",
        "top_similarity": None,
        "retrieved_sources": [],
        "answer": "",
        "verify_failed_reason": "",
        "attempts": 0,
        "latency_ms": 0.0,
        "model_name": MODEL_NAME,
    }
    try:
        retrieval_result = retrieve(question)
        record["search_query"] = str(retrieval_result.get("search_query", ""))
        record["masked_question"] = str(retrieval_result.get("question", ""))
        debug = {
            "search_query": str(retrieval_result.get("search_query", "")),
            "raw_reply": "",
            "verify_failed_reason": "",
            "error": "",
        }
        if retrieval_result["status"] != "ok":
            status = str(retrieval_result["status"])
            record["status"] = (
                status
                if status in {"invalid", "not_found_retrieval"}
                else "error"
            )
            answer = str(retrieval_result["message"])
            record["answer"] = answer
            return {"answer": answer, "sources": [], "debug": debug}

        masked_question = cast(str, retrieval_result["question"])
        chunks = cast(
            list[dict[str, str | float]],
            retrieval_result["chunks"],
        )
        if chunks:
            similarity = chunks[0].get("similarity")
            if isinstance(similarity, (int, float)):
                record["top_similarity"] = float(similarity)
            retrieved_sources = []
            for chunk in chunks:
                retrieved_source: dict[str, str | float] = {
                    "source": str(chunk["source"]),
                    "location": str(chunk["location"]),
                }
                rerank_score = chunk.get("rerank_score")
                if isinstance(rerank_score, (int, float)):
                    retrieved_source["rerank_score"] = float(rerank_score)
                retrieved_sources.append(retrieved_source)
            record["retrieved_sources"] = retrieved_sources

        user_prompt = build_user_prompt(masked_question, chunks)
        for attempt in range(2):
            try:
                record["attempts"] = attempt + 1
                raw_reply, token_usage = call_llm_with_usage(
                    SYSTEM_PROMPT, user_prompt
                )
                if token_usage is not None:
                    record["token_usage"] = token_usage
                debug["raw_reply"] = raw_reply
                reply = normalize_text(raw_reply)
            except Exception as error:
                error_details = (
                    f"{type(error).__name__}: {_safe_error_message(error)}"
                )
                print(error_details)
                debug["error"] = error_details
                record["status"] = "error"
                record["error_message"] = error_details
                record["answer"] = _LLM_ERROR
                return {"answer": _LLM_ERROR, "sources": [], "debug": debug}

            citations = [
                int(number) for number in re.findall(r"\[(\d+)\]", reply)
            ]
            if reply.strip() != _NO_ANSWER and not citations:
                verify_failed_reason = "no_citations"
            elif any(
                number < 1 or number > len(chunks) for number in citations
            ):
                verify_failed_reason = "citation_out_of_range"
            elif not numbers_grounded(reply, chunks):
                verify_failed_reason = "number_not_grounded"
            else:
                debug["verify_failed_reason"] = ""
                break

            debug["verify_failed_reason"] = verify_failed_reason
            record["verify_failed_reason"] = verify_failed_reason
            if (
                attempt == 0
                and reply.strip() != _NO_ANSWER
                and verify_failed_reason
                in {"no_citations", "citation_out_of_range"}
            ):
                continue
            record["status"] = "verify_failed"
            record["answer"] = _UNVERIFIABLE_ANSWER
            return {
                "answer": _UNVERIFIABLE_ANSWER,
                "sources": [],
                "debug": debug,
            }

        sources = []
        seen_citations = set()
        for number in citations:
            if number in seen_citations:
                continue
            seen_citations.add(number)
            chunk = chunks[number - 1]
            sources.append(
                {
                    "source": str(chunk["source"]),
                    "location": str(chunk["location"]),
                }
            )

        record["status"] = (
            "not_found_llm" if reply.strip() == _NO_ANSWER else "ok"
        )
        record["answer"] = reply
        record["verify_failed_reason"] = debug["verify_failed_reason"]
        return {"answer": reply, "sources": sources, "debug": debug}
    except Exception as error:
        record["status"] = "error"
        record["error_message"] = (
            f"{type(error).__name__}: {_safe_error_message(error)}"
        )
        raise
    finally:
        record["latency_ms"] = (perf_counter() - started_at) * 1000
        log_request(record)
