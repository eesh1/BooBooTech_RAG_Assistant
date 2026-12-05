import unittest
from unittest.mock import Mock, call, patch

from src.retrieval import retrieve


class RetrieveTests(unittest.TestCase):
    @patch("src.retrieval.search")
    @patch("src.retrieval.rerank")
    @patch("src.retrieval.rewrite_query", return_value="leave approval")
    @patch(
        "src.retrieval.mask_pii",
        return_value=("masked [EMAIL]  question [PHONE]", ["EMAIL", "PHONE"]),
    )
    @patch(
        "src.retrieval.validate_question",
        return_value=(True, "question with alice@example.com"),
    )
    def test_merges_and_sorts_original_and_rewritten_search_results(
        self,
        validate_question: Mock,
        mask_pii: Mock,
        rewrite_query: Mock,
        rerank: Mock,
        search: Mock,
    ) -> None:
        original_chunks = [
            {"chunk_id": "a", "similarity": 0.7, "source": "a.pdf"},
            {"chunk_id": "b", "similarity": 0.8, "source": "b.pdf"},
            {"chunk_id": "c", "similarity": 0.5, "source": "c.pdf"},
            {"chunk_id": "d", "similarity": 0.6, "source": "d.pdf"},
            {"chunk_id": "e", "similarity": 0.4, "source": "e.pdf"},
            {"chunk_id": "f", "similarity": 0.9, "source": "f.pdf"},
            {"chunk_id": "g", "similarity": 0.35, "source": "g.pdf"},
        ]
        rewritten_chunks = [
            {"chunk_id": "a", "similarity": 0.95, "source": "a.pdf"},
            {"chunk_id": "b", "similarity": 0.75, "source": "b.pdf"},
            {"chunk_id": "h", "similarity": 0.89, "source": "h.pdf"},
            {"chunk_id": "i", "similarity": 0.33, "source": "i.pdf"},
        ]
        search.side_effect = [original_chunks, rewritten_chunks]
        rerank.side_effect = lambda query, chunks, top_n: [
            {**chunk, "rerank_score": float(chunk["similarity"])}
            for chunk in sorted(
                chunks,
                key=lambda chunk: float(chunk["similarity"]),
                reverse=True,
            )[:top_n]
        ]

        result = retrieve("question with alice@example.com")

        validate_question.assert_called_once_with(
            "question with alice@example.com"
        )
        mask_pii.assert_called_once_with("question with alice@example.com")
        rewrite_query.assert_called_once_with(
            "masked [EMAIL]  question [PHONE]"
        )
        self.assertEqual(
            search.call_args_list,
            [
                call("masked [EMAIL]  question [PHONE]", top_k=8),
                call("leave approval", top_k=8),
            ],
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["question"], "masked [EMAIL]  question [PHONE]")
        self.assertEqual(result["search_query"], "leave approval")
        rerank.assert_called_once()
        rerank_query, rerank_candidates = rerank.call_args.args
        self.assertEqual(rerank_query, "masked question")
        self.assertEqual(
            [chunk["chunk_id"] for chunk in rerank_candidates],
            ["a", "f", "h", "b", "d", "c", "e", "g", "i"],
        )
        self.assertEqual(rerank.call_args.kwargs, {"top_n": 5})
        chunks = result["chunks"]
        self.assertEqual(
            [chunk["chunk_id"] for chunk in chunks],
            ["a", "f", "h", "b", "d"],
        )
        self.assertEqual(chunks[0]["similarity"], 0.95)
        self.assertIn("rerank_score", chunks[0])

    @patch(
        "src.retrieval.search",
        side_effect=[
            [{"chunk_id": "original", "similarity": 0.1}],
            [{"chunk_id": "rewritten", "similarity": 0.2}],
        ],
    )
    @patch("src.retrieval.rerank")
    @patch("src.retrieval.rewrite_query", return_value="rewritten search")
    @patch("src.retrieval.mask_pii", return_value=("masked question", []))
    @patch("src.retrieval.validate_question", return_value=(True, "question"))
    def test_not_found_result_includes_queries_for_logging(
        self,
        validate_question: Mock,
        mask_pii: Mock,
        rewrite_query: Mock,
        rerank: Mock,
        search: Mock,
    ) -> None:
        result = retrieve("question")

        validate_question.assert_called_once_with("question")
        mask_pii.assert_called_once_with("question")
        rewrite_query.assert_called_once_with("masked question")
        self.assertEqual(result["status"], "not_found_retrieval")
        self.assertEqual(result["question"], "masked question")
        self.assertEqual(result["search_query"], "rewritten search")
        self.assertEqual(search.call_count, 2)
        rerank.assert_not_called()
        self.assertEqual(
            search.call_args_list,
            [
                call("masked question", top_k=8),
                call("rewritten search", top_k=8),
            ],
        )


if __name__ == "__main__":
    unittest.main()
