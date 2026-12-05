from src.retrieval import retrieve
from src.vector_store import search
from src.llm import call_llm
from src.prompts import SYSTEM_PROMPT, build_user_prompt

q = "how do i apply for leave"
r = retrieve(q)
print("status:", r["status"], "| search_query:", r.get("search_query"))
for c in r.get("chunks", []):
    print(round(c.get("similarity", 0), 3), c["source"], c["location"])
if r["status"] == "ok":
    print("RAW:", call_llm(SYSTEM_PROMPT, build_user_prompt(r["question"], r["chunks"])))
else:
    print("direct search on original:", [(round(x["similarity"], 3), x["source"], x["location"]) for x in search(q, 4)])