from src.answer import answer_question

for q in ["how do i apply for leave",
          "My phone number is 98765 43210. How do i apply for leave?",
          "Who won the cricket world cup?"]:
    r = answer_question(q)
    print("\nQ:", q)
    print("A:", r["answer"])
    print("sources:", r["sources"])