from src.chunking import chunk_records
from src.ingest import load_all
from src.vector_store import build_index


def main() -> None:
    """Load source records, chunk them, and rebuild the knowledge base."""
    records = load_all()
    chunks = chunk_records(records)
    build_index(chunks)
    print(f"Indexed {len(records)} records and {len(chunks)} chunks.")
    print("Knowledge base rebuilt.")


if __name__ == "__main__":
    main()
