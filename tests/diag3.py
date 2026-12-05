from src.llm import rewrite_query
from src.answer import answer_question

q = "So imagine I am a new joinee and I need to obtain leave. But I don't know whom to approach. help"
print("Rewritten:", rewrite_query(q))
print(answer_question(q))