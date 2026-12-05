import unittest
from unittest.mock import Mock, patch

from src.vector_store import rerank, search


class SearchTests(unittest.TestCase):
    @patch("src.vector_store.embed_texts", return_value=[[0.1, 0.2]])
    @patch("src.vector_store.client")
    def test_includes_chunk_id_with_search_result(
        self, client: Mock, embed_texts: Mock
    ) -> None:
        collection = Mock()
        collection.query.return_value = {
            "ids": [["chunk-1"]],
            "documents": [["The policy text"]],
            "metadatas": [[{"source": "policy.pdf", "location": "p1"}]],
            "distances": [[0.2]],
        }
        client.get_collection.return_value = collection

        result = search("policy", top_k=8)

        self.assertEqual(
            result,
            [
                {
                    "chunk_id": "chunk-1",
                    "text": "The policy text",
                    "source": "policy.pdf",
                    "location": "p1",
                    "similarity": 0.8,
                }
            ],
        )
        embed_texts.assert_called_once_with(["policy"])
        collection.query.assert_called_once()


class RerankTests(unittest.TestCase):
    @patch(
        "src.vector_store.cross_encoder.predict",
        return_value=[0.1, 0.9, 0.5],
    )
    def test_scores_sorts_and_limits_results(self, predict: Mock) -> None:
        results = [
            {"text": "first", "similarity": 0.9},
            {"text": "second", "similarity": 0.8},
            {"text": "third", "similarity": 0.7},
        ]

        reranked = rerank("masked question", results, top_n=2)

        predict.assert_called_once_with(
            [
                ("masked question", "first"),
                ("masked question", "second"),
                ("masked question", "third"),
            ]
        )
        self.assertEqual(
            [result["text"] for result in reranked],
            ["second", "third"],
        )
        self.assertEqual(
            [result["rerank_score"] for result in reranked],
            [0.9, 0.5],
        )


if __name__ == "__main__":
    unittest.main()
