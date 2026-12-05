from src.ingest import load_all
from src.answer import answer_question

# (question, keywords that would prove the answer exists in the docs)
TRAPS = [
    ("How much is unused Earned Leave encashed per day?", ["per day", "encash"]),
    ("Is there a sabbatical or study leave?", ["sabbatical", "study leave"]),
    ("Can I buy out my notice period?", ["buyout", "buy out", "buy-out"]),
    ("What is the annual bonus percentage?", ["bonus"]),
    ("What is the laptop replacement cycle?", ["replacement", "refresh cycle"]),
]

corpus = [r["text"].lower() for r in load_all()]
for q, kws in TRAPS:
    hits = [(k, sum(k in t for t in corpus)) for k in kws]
    print("\nQ:", q)
    print("keyword hits in docs:", hits)
    print("A:", answer_question(q)["answer"])