from src.vector_store import search

q = "leave application process"
res = search(q, 40)
for i, c in enumerate(res, 1):
    if "designated" in c["text"].lower() and "leave" in c["text"].lower():
        print("rank", i, round(c["similarity"], 3), c["source"], c["location"])
print("total results:", len(res))