import logging
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.answer import answer
from app.ingest import ingest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("mini-rag")
app = FastAPI(title="Mini RAG")

class Doc(BaseModel):
    title: str = Field("Untitled", max_length=200)
    text: str = Field(min_length=1, max_length=100_000)

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

def run(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except httpx.HTTPStatusError as e:
        log.error("provider error %s: %s", e.response.status_code, e.response.text[:300])
        if e.response.status_code == 429:
            raise HTTPException(429, "Free-tier rate limit reached. Wait a minute and retry.")
        raise HTTPException(502, "An AI provider returned an error.")
    except Exception:
        log.exception("request failed")
        raise HTTPException(500, "Something went wrong on the server.")

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/api/ingest")
def add(doc: Doc):
    n = run(ingest, doc.text, doc.title)
    log.info("ingested %s chunks", n)
    return {"chunks": n}

@app.post("/api/ask")
def ask(q: Query):
    out = run(answer, q.question)
    log.info("answered in %ss", out["total_s"])
    return out
