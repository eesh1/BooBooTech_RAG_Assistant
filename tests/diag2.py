from src.vector_store import search

queries = [
    "So imagine I am a new joinee and I need to obtain leave. But I don't know whom to approach. help",
    "Who approves leave requests and how do I apply for leave?",
]
for q in queries:
    print("\nQ:", q[:70])
    for c in search(q, 5):
        print(round(c["similarity"], 3), c["source"], c["location"])