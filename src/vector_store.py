import chromadb
from sentence_transformers import CrossEncoder

from src.embeddings import embed_texts


client = chromadb.PersistentClient(path="data/chroma")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def build_index(chunks: list[dict[str, str]]) -> None:
    """Replace the knowledge base collection with the supplied embedded chunks."""
    collection_name = "knowledge_base"
    if any(
        collection.name == collection_name for collection in client.list_collections()
    ):
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if chunks:
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embed_texts(texts)
        original_ids = [chunk["chunk_id"] for chunk in chunks]
        reserved_ids = set(original_ids)
        used_ids = set()
        duplicate_counts = {}
        ids = []

        for original_id in original_ids:
            unique_id = original_id
            if unique_id in used_ids:
                duplicate_number = duplicate_counts.get(original_id, 1)
                unique_id = f"{original_id}::dup{duplicate_number}"
                while unique_id in used_ids or unique_id in reserved_ids:
                    duplicate_number += 1
                    unique_id = f"{original_id}::dup{duplicate_number}"
                duplicate_counts[original_id] = duplicate_number + 1
            used_ids.add(unique_id)
            ids.append(unique_id)

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {"source": chunk["source"], "location": chunk["location"]}
                for chunk in chunks
            ],
        )

    print(f"Indexed {len(chunks)} chunks.")


def search(query: str, top_k: int = 4) -> list[dict[str, str | float]]:
    """Return the closest indexed chunks with cosine similarity scores."""
    collection = client.get_collection(name="knowledge_base")
    results = collection.query(
        query_embeddings=embed_texts([query]),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for chunk_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = round(1 - distance, 3)
        matches.append(
            (
                similarity,
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source": metadata["source"],
                    "location": metadata["location"],
                    "similarity": similarity,
                },
            )
        )

    matches.sort(key=lambda match: match[0], reverse=True)
    return [match for _, match in matches]


def rerank(
    query: str,
    results: list[dict[str, str | float]],
    top_n: int = 5,
) -> list[dict[str, str | float]]:
    """Rerank search results by cross-encoder relevance score."""
    if not results or top_n <= 0:
        return []

    pairs = [(query, str(result["text"])) for result in results]
    scores = cross_encoder.predict(pairs)
    reranked_results = [
        {**result, "rerank_score": float(score)}
        for result, score in zip(results, scores)
    ]
    reranked_results.sort(
        key=lambda result: float(result["rerank_score"]),
        reverse=True,
    )
    return reranked_results[:top_n]
