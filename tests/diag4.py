from src.llm import rewrite_query, call_llm
from src.retrieval import retrieve
from src.prompts import SYSTEM_PROMPT, build_user_prompt

q = "So imagine I am a new joinee and I need to obtain leave. But I don't know whom to approach. help"

print("Rewritten:", rewrite_query(q))
r = retrieve(q)
print("Status:", r["status"])
for i, c in enumerate(r.get("chunks", []), 1):
    print(i, round(c["similarity"], 3), c["source"], c["location"])
if r["status"] == "ok":
    print("\nRaw LLM reply:\n", call_llm(SYSTEM_PROMPT, build_user_prompt(r["question"], r["chunks"])))