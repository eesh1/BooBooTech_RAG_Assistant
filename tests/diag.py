from src.retrieval import retrieve
from src.vector_store import search

q = "So imagine I am a new joinee and I need to obtain leave. But I don't know whom to approach. help"

print("status:", retrieve(q)["status"])
for c in search(q, 5):
    print(round(c["similarity"], 3), c["source"], c["location"])