from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.answer import answer_question


app = FastAPI()


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, object]:
    start = perf_counter()
    try:
        result = answer_question(request.question)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred.",
        ) from None

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": (perf_counter() - start) * 1000,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
