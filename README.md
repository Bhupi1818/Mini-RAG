# Mini RAG

Paste text, ask questions, get answers with inline citations.

- Live: https://mini-rag-rh2r.onrender.com
- Resume: https://drive.google.com/file/d/117aDIInI9ahG3VUbIyOAfeYQX5X6ekmU/view?usp=drive_link

## Architecture

```mermaid
flowchart LR
  UI[Web page] --> API[FastAPI]
  API --> C[Chunk] --> E[Jina embeddings] --> Q[(Qdrant Cloud)]
  API --> QE[Embed question] --> Q
  Q --> M[MMR] --> R[Jina reranker] --> L[Groq LLM] --> UI
```

## Settings

- Chunking: 1,000 tokens, 120 overlap (12%), counted with tiktoken cl100k_base
- Embeddings: jina-embeddings-v5-text-small, 1024 dimensions
- Index: Qdrant collection `mini_rag`, cosine distance, keyword index on `doc_id`
- Upsert: ID is UUIDv5 of document and position; same title replaces old chunks
- Metadata: title, source, section, position, doc_id, text
- Retrieval: top 20, MMR to 10 (lambda 0.7)
- Reranker: jina-reranker-v3.5, top 4, score above 0
- LLM: openai/gpt-oss-120b on Groq, temperature 0
- Hosting: Render free web service

## Quick start

```bash
git clone https://github.com/Bhupi1818/Mini-RAG.git && cd Mini-RAG
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
uvicorn app.main:app --reload
```

Run the evaluation (this clears the collection): `python -m eval.run`

## Remarks

- Limits: Render sleeps when idle (first load can take about a minute), Qdrant suspends unused free clusters, Groq has a low tokens-per-minute limit.
- Trade-offs: token counts are approximate; section labels only detect `#` headings and are approximate; text input only; cost estimate covers the LLM only.
- All visitors share one collection and there is no login, so do not paste private text.
- Next: per-user collections, file upload, better section detection, a larger gold set.
- Attribution: built with help from Claude (AI assistant).

## Evaluation

| Question | Expected | Result |
|---|---|---|
| Who founded TechNova AI, and in which year? | Rahul Sharma, Priya Verma, 2021 | Pass |
| What is the monthly subscription price of NovaAnalytics? | 4,999 | Pass |
| How many employees are in Data Science? | 20 | Pass |
| What is the monthly stipend for technical interns? | 15,000 | Pass |
| What is the CEO's favourite food? | No answer | Pass |

Success rate: 5/5. The set is small and uses one short document, so it checks the pipeline rather than measuring retrieval precision or recall.
