import json, time
from src.llm import rewrite_query
from src.vector_store import search

items = []
for path in ["tests/eval_set.json", "tests/eval_fresh.json"]:
    items += json.load(open(path, encoding="utf-8"))
items += [{"type": "answer", "question": "how do i apply for leave"},
          {"type": "answer", "question": "what's cricket"}]

rows = []
for it in items:
    q = it["question"]
    rq = rewrite_query(q)
    time.sleep(1)
    rows.append((it["type"], round(search(q, 1)[0]["similarity"], 3),
                 round(search(rq, 1)[0]["similarity"], 3), q[:50]))

for r in sorted(rows):
    print(*r)