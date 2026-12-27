import os
import httpx
import numpy as np
from app.ingest import db, embed, ingest, models, COLLECTION

def mmr(query, points, k=10, lam=0.7):
    vecs = np.array([p.vector for p in points])  # unit length, so dot = cosine
    rel = vecs @ np.array(query)
    chosen, rest = [], list(range(len(points)))
    while rest and len(chosen) < k:
        def score(i):
            dup = max((vecs[i] @ vecs[j] for j in chosen), default=0)
            return lam * rel[i] - (1 - lam) * dup
        best = max(rest, key=score)
        chosen.append(best)
        rest.remove(best)
    return [points[i] for i in chosen]

def rerank(question, chunks, top_n=4):
    r = httpx.post(
        "https://api.jina.ai/v1/rerank",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": "jina-reranker-v3.5", "query": question,
              "documents": [c["text"] for c in chunks], "top_n": top_n},
        timeout=60)
    r.raise_for_status()
    return [{**chunks[x["index"]], "score": x["relevance_score"]}
            for x in r.json()["results"]]

def retrieve(question):
    q = embed([question], task="retrieval.query")[0]
    hits = db.query_points(COLLECTION, query=q, limit=20,
                           with_payload=True, with_vectors=True).points
    if not hits:
        return []
    return rerank(question, [p.payload for p in mmr(q, hits)])

if __name__ == "__main__":
    # remove the step 2 dummy document
    db.delete(COLLECTION, points_selector=models.Filter(must=[
        models.FieldCondition(key="doc_id",
                              match=models.MatchValue(value="paste:test"))]))
    ingest("The Eiffel Tower is in Paris and opened in 1889.", title="eiffel")
    ingest("Python was created by Guido van Rossum.", title="python")
    ingest("The Taj Mahal is in Agra, built by Shah Jahan.", title="taj")
    for c in retrieve("Who created Python?"):
        print(round(c["score"], 3), c["title"])
