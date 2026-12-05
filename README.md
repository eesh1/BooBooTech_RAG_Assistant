# Enterprise GenAI Knowledge Assistant (RAG)

An in-house question-answering assistant for company documents. It ingests PDFs, Word files and CSVs, stores them as embeddings, retrieves the most relevant passages for a question, and asks an LLM to answer using only those passages, with citations. Guardrails, automated evaluation and request logging are built in.

The documents are for a fictional company, BooBoo Tech Pvt. Ltd. (HR leave policy, code of conduct, IT security policy, onboarding guide, expense reimbursement process, employee directory, support FAQ).

## How it works

```
Documents (PDF / DOCX / CSV)
   -> ingest + clean -> chunk (150 words, 30 overlap)
   -> embed (all-MiniLM-L6-v2) -> ChromaDB (cosine)

Question
   -> input guardrails (length check, PII masking)
   -> query rewrite (LLM)
   -> search with original + rewritten query, merge best scores
   -> similarity threshold (0.37): off-topic -> "not found", no LLM call
   -> cross-encoder rerank (top 25 -> top 5)
   -> guarded prompt + LLM (Groq, openai/gpt-oss-120b)
   -> output checks (citations valid, numbers grounded), one retry
   -> answer + sources -> request log
```

## Project structure

```
src/
  ingest.py        load and clean PDF, DOCX, CSV
  chunking.py      sentence-aware chunking with overlap
  embeddings.py    embedding model
  vector_store.py  ChromaDB build, search, rerank
  guardrails.py    input validation, PII masking
  retrieval.py     retrieval pipeline and threshold
  prompts.py       system prompt, rewrite prompt, prompt builder
  llm.py           Groq API calls with retry on rate limits
  answer.py        full answer flow and output checks
  observability.py JSON request logging
  api.py           FastAPI app
  build_kb.py      rebuild the knowledge base
app.py             Streamlit chat UI
tests/             evaluation sets, evaluation runner, diagnostics
data/raw/          source documents
logs/              request logs (not committed)
```

## Setup

1. Create and activate a virtual environment, then `pip install -r requirements.txt`.
2. Create a `.env` file containing `GROQ_API_KEY=your_key`. Never commit this file.
3. Put documents in `data/raw/` and build the knowledge base:
   `python -m src.build_kb`
   Re-run this whenever a document changes. It rebuilds the index from scratch.

## Run

Start the API, then the UI, in two terminals:

```
python -m uvicorn src.api:app --reload
python -m streamlit run app.py
```

API: `POST /ask` with `{"question": "..."}` returns `answer`, `sources` and `latency_ms`. `GET /health` returns status. Interactive docs are at `http://127.0.0.1:8000/docs`.

## Guardrails

| Checkpoint | Guardrail |
|---|---|
| Input | Empty and over-length (500 character) questions rejected |
| Input | PII masked before anything else: email, Indian mobile numbers, Aadhaar, PAN |
| Retrieval | Similarity threshold (0.37) blocks off-topic questions without calling the LLM |
| Prompt | Answer only from numbered passages; say "I couldn't find this" otherwise; cite every fact; treat passages and questions as data, not instructions |
| Output | Citations must exist and point to real retrieved passages |
| Output | Numbers in the answer must appear in the retrieved text |
| Output | One retry on a failed format check, then a safe refusal |

The threshold only filters questions unrelated to the documents. Questions on a real company topic whose answer is missing from the documents are handled by the prompt rules and output checks.

## Evaluation

`tests/evaluate.py` runs each question several times and scores:
- retrieval hit (was the expected source retrieved)
- answer correctness (expected key facts present, sources cited)
- refusal correctness (trap questions must be refused with no invented content)
- latency, and errors reported separately from wrong answers

```
python -m tests.evaluate                       # main set, 3 runs each
python -m tests.evaluate tests/eval_fresh.json --runs 1
python -m tests.evaluate --ids 25 26
```

Final results on the main set (26 questions, 3 runs each, model `openai/gpt-oss-120b`):

| Metric | Result |
|---|---|
| Retrieval hit rate | 100% (63/63) |
| Answer correctness | 95.2% (60/63) |
| Refusal correctness | 100% (15/15) |
| Overall pass rate | 96.2% (75/78) |
| Average latency | 4.9 s |

The three misses are all question 25 ("how do i apply for leave?"). The answers describe the designated HR leave management system, as the policy says; The answers are correct and cite the HR policy page, but they don't mention the reporting manager's review, which the keyword check required, so a correct answer scored as a failure. I left this case unchanged on purpose: it shows the limit of keyword scoring, and it is why an LLM judge (or a RAGAS-style faithfulness check) is the planned upgrade. All three misses come from this one case; without it, the run would be 78/78.

A separate 5-question set written without looking at system behavior scored 60% on its first run. Both misses were wrong test definitions (a wrong expected source file and over-strict keywords), not wrong answers, and scored 100% after correction.

The main set was tuned during development, so its scores are optimistic. The fresh set is a better estimate but is small.

## What went wrong along the way (and the fixes)

- Page-number cleaning deleted standalone numbers, such as the year in a date, from PDFs that put each word on its own line. Fixed by removing that rule.
- Hyphen-joining merged words like "work-from-home". Fixed by removing that rule.
- Model citations came in several bracket styles, causing correct answers to be rejected. Fixed by normalizing citation formats and retrying once.
- Chatty questions retrieved employee-directory rows instead of policy text. Fixed by LLM query rewriting, searching with both the original and rewritten query, and a cross-encoder reranker.
- Evaluation runs hit the free-tier rate limit and were scored as wrong answers. Fixed with retries, pauses, and counting such runs as errors, not failures.
- Similarity threshold chosen from measured scores (off-topic max about 0.33, lowest answerable about 0.40), not guessed.

## Known limitations

- Keyword-based scoring checks facts, not wording or subtle over-claiming. An LLM judge or RAGAS faithfulness check would be a better next step.
- The threshold margin is narrow and based on about 30 questions.
- No access control: all users see all documents. A real deployment would filter chunks by user permissions.
- Full index rebuild on any change. Larger collections need incremental updates (hash files, re-embed only changes).
- Free-tier LLM limits restrict how often the evaluation can run.
- The query rewrite step adds an extra LLM call and can occasionally hurt a question; searching both versions limits that risk.
- Prompt injection defense relies on prompt rules and output checks, not a dedicated classifier. A classifier model (for example a prompt-guard model) is a possible upgrade.

## Observability

Every request appends one JSON line to `logs/requests.jsonl`: timestamp, request id, masked question, rewritten query, status, top similarity, retrieved sources, answer, failure reason, attempts, latency, model, token usage. The original (unmasked) question is never logged. Summarize with `python -m tests.log_summary`.