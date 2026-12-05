from src.answer import answer_question

q = "So imagine I am a new joinee and I need to obtain leave. But I don't know whom to approach. help"

for i in range(10):
    r = answer_question(q)
    d = r.get("debug", {})
    ok = "couldn't verify" not in r["answer"]
    print(i + 1, "OK " if ok else "FAIL", "| query:", d.get("search_query"), "| reason:", d.get("verify_failed_reason"))
    if not ok:
        print("   RAW:", d.get("raw_reply"))