import json
from src.retrieval import retrieve

items = json.load(open("tests/eval_fresh.json", encoding="utf-8"))
for it in items:
    if it["id"] in (2, 4):
        print("\nQ:", it["question"])
        print("expected_source:", it.get("expected_source"))
        print("keywords:", it.get("keywords"))
        r = retrieve(it["question"])
        print("status:", r["status"])
        for c in r.get("chunks", []):
            print(" ", c["source"], "|", c["location"], "|", c["text"][:90].replace("\n", " "))