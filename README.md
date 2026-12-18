# Mini RAG — Retrieval-Augmented Q&A

**Live app:** https://kanishkasapra16.github.io/mini-rag-assessment/
**Author:** Kanishka Sapra — B.Tech Artificial Intelligence & Data Science (2027), PIET Panipat (Kurukshetra University)
**Resume / Portfolio:** https://kanishkasapra16.github.io/ · **LinkedIn:** https://www.linkedin.com/in/kanishka-sapra/

A hosted Mini RAG application built for the Predusk (ProcessVenue) AI Intern
take-home assessment. Ask a question and the app retrieves the most relevant
passages from a knowledge base, reranks them, and returns a grounded answer
with **inline citations** like `[1]`, `[2]` that map to the source chunks
shown below the answer.

## Architecture

```
data/documents.json  (10 documents: RAG, chunking, embeddings, reranking,
        │              citations, agents, APIs, deployment, analytics, evaluation)
        ▼
Chunking        500-char chunks, 80-char overlap, sentence-boundary aware,
        │       metadata preserved (title, source, chunk id)  → 18 chunks
        ▼
Embedding       TF-IDF sparse vectors (stemmed tokens, sublinear TF, IDF,
        │       L2-normalised) — in-browser vector store
        ▼
Retrieval       cosine similarity, top-8 candidates (recall-oriented)
        ▼
Reranking       BM25 + exact-phrase boost + title-match boost → top 3
        ▼
Answer          extractive grounded answer: best sentences from the top
                chunks, each with an inline citation [n]; if nothing is
                retrieved, the app says so instead of inventing facts
        ▼
Frontend        static HTML/CSS/JS on GitHub Pages (free hosting),
                zero backend, zero API keys, works for every visitor
```

The same pipeline is implemented twice, with identical scoring:

- `app.js` — runs the full pipeline in the browser (what the live demo uses).
- `rag.py` — Python reference implementation + stdlib HTTP API
  (`POST /ask {"question": "..."}`), containerised by the `Dockerfile`
  for backend hosting (Render/Railway/any Docker host).

### Design choice: no paid LLM / vector-DB key

The assessment asks for a hosted RAG app with a cloud vector DB and LLM
answers. This submission deliberately uses **no external API key**, so the
live link works for any reviewer at any time and never breaks on quota or
billing. The swap-in points are isolated and documented in code:

| Layer | This submission | Production swap-in |
|---|---|---|
| Embeddings | TF-IDF sparse vectors + stemming | Dense embeddings (OpenAI `text-embedding-3-small` / sentence-transformers) |
| Vector store | In-browser / in-memory store | pgvector, Pinecone, or Qdrant (cloud) |
| Reranker | BM25 + phrase + title boost | Cross-encoder reranker (e.g. Cohere Rerank / bge-reranker) |
| Generation | Extractive cited sentences (max faithfulness) | LLM abstractive answer constrained to cited chunks |
| Hosting | GitHub Pages (static, free) | Dockerised `rag.py` API + static frontend |

Extractive answering was chosen over faking an LLM: every sentence in the
answer is verbatim from a cited chunk, so faithfulness is guaranteed and
verifiable — the core property RAG citations exist for.

## Run locally

```bash
# Frontend (any static server)
python3 -m http.server 8000
# open http://localhost:8000

# Python CLI
python3 rag.py "Why does RAG reduce hallucinations?"

# Python API
python3 rag.py --serve 8000
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How does reranking improve answers?"}'

# Docker
docker build -t mini-rag . && docker run -p 8000:8000 mini-rag

# Tests (chunking, eval set, honest no-answer behaviour)
python3 -m pytest tests -q
```

## Evaluation — 5 Q/A pairs

Expected vs actual (full machine-readable results in `eval-results.json`,
asserted by `tests/test_rag.py`). All 5 questions retrieve the expected
document as the top source, and every answer carries inline citations.

| # | Question | Expected top source | Actual top source | Actual answer (abridged) |
|---|---|---|---|---|
| 1 | Why does RAG reduce hallucinations? | rag-basics | rag-basics#0 ✅ | "RAG reduces hallucinations because answers can cite retrieved sources. [1] Retrieval-Augmented Generation, or RAG, combines a retriever with a generator. [1] …" |
| 2 | How does reranking improve answer quality? | reranking | reranking#1 ✅ | "Reranking usually improves answer quality more than increasing the number of retrieved chunks. [1] …" |
| 3 | What chunk size and overlap should I use? | chunking | chunking#0 ✅ | "A common strategy is fixed-size chunking with overlap, for example 500 characters per chunk with 80 characters of overlap … [1]" |
| 4 | How do I evaluate a RAG system? | evaluation | evaluation#0 ✅ | "RAG evaluation uses a fixed set of question and expected-answer pairs. [1] …" |
| 5 | How should AI agents be made reliable with guardrails? | agents | agents#0 ✅ | "Reliable agents need guardrails: limited tool permissions, input validation, timeouts, and human approval for irreversible actions. [1] …" |

Retrieval quality note: a light stemmer (evaluate / evaluation / evaluating
→ same stem) was added after the eval set caught a miss on question 4 —
exactly what the eval set is for.

## Remarks

- **Availability:** I am available for the full 6-month paid internship,
  on-site in Jaipur, and can produce a college NOC.
- **Background fit:** B.Tech AI & Data Science (2027) with three data
  internships (HashStudioz, Pickl.AI, AppSquadz); Python, SQL, Power BI,
  Microsoft Fabric. This project extends that into AI engineering:
  retrieval pipelines, embeddings, reranking, evaluation, and deployment.
- **What I would do next with more time:** dense embeddings + pgvector,
  an LLM generation layer with citation verification, streaming responses,
  LangGraph agent tooling on top of the retriever, and a larger eval set
  with recall@k / faithfulness tracking in CI.
- **Honesty note:** the live demo uses retrieval + extractive cited
  answering with no external LLM key, as documented above, so reviewers
  can verify every claim against its cited chunk.

## Repository layout

```
index.html / styles.css / app.js   hosted frontend (GitHub Pages)
data/documents.json                knowledge base (10 documents)
rag.py                             Python pipeline + HTTP API
Dockerfile                         backend container
eval.json / eval-results.json      5 Q/A eval pairs, expected vs actual
tests/test_rag.py                  chunking + eval + no-answer tests
.github/workflows/pages.yml        GitHub Pages deployment (CI/CD)
```
