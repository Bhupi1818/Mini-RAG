import os, re, uuid
import httpx, tiktoken
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()
COLLECTION, DIM = "mini_rag", 1024
CHUNK, OVERLAP = 1000, 120
enc = tiktoken.get_encoding("cl100k_base")  # approximate token count
db = QdrantClient(url=os.environ["QDRANT_URL"],
                  api_key=os.environ["QDRANT_API_KEY"], timeout=30)

def chunk(text):
    tokens = enc.encode(text)
    out = []
    for pos, start in enumerate(range(0, len(tokens), CHUNK - OVERLAP)):
        piece = enc.decode(tokens[start:start + CHUNK])
        # section = last markdown heading seen up to the end of this chunk
        seen = enc.decode(tokens[:start + CHUNK])
        heads = re.findall(r"^#+\s+(.+)$", seen, re.M)
        out.append({"text": piece, "position": pos,
                    "section": heads[-1] if heads else "Body"})
        if start + CHUNK >= len(tokens):
            break
    return out

def embed(texts, task="retrieval.passage"):
    r = httpx.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": "jina-embeddings-v5-text-small",
              "task": task, "input": texts},
        timeout=60)
    r.raise_for_status()
    return [d["embedding"] for d in r.json()["data"]]

def setup():
    if not db.collection_exists(COLLECTION):
        db.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=DIM, distance=models.Distance.COSINE))
    db.create_payload_index(COLLECTION, "doc_id",
                            models.PayloadSchemaType.KEYWORD)

def ingest(text, title="Untitled", source="paste"):
    if not text.strip():
        raise ValueError("Text is empty")
    setup()
    doc_id = f"{source}:{title}"
    chunks = chunk(text)
    vectors = []
    for i in range(0, len(chunks), 32):
        vectors += embed([c["text"] for c in chunks[i:i + 32]])
    # replace any older version of this document
    db.delete(COLLECTION, points_selector=models.Filter(must=[
        models.FieldCondition(key="doc_id",
                              match=models.MatchValue(value=doc_id))]))
    db.upsert(COLLECTION, points=[
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{c['position']}")),
            vector=v,
            payload={**c, "doc_id": doc_id, "title": title, "source": source})
        for c, v in zip(chunks, vectors)])
    return len(chunks)

if __name__ == "__main__":
    n = ingest("# Demo\nQdrant stores vectors. " * 300, title="test")
    print("chunks:", n, "| points in DB:", db.count(COLLECTION).count)
