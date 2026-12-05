from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode texts as normalized embedding vectors in batches of 32."""
    return model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32,
    ).tolist()
