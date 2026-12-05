from functools import lru_cache

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_COLLECTION, CHROMA_DIR

MAX_RESULTS = 5


@lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR),
                                       settings=Settings(anonymized_telemetry=False))   # stay offline
    return client.get_collection(CHROMA_COLLECTION)


def search_health_docs(query: str, k: int = 3) -> dict:
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string"}
    k = max(1, min(int(k), MAX_RESULTS))
    try:
        res = _collection().query(query_texts=[query], n_results=k)
    except Exception as e:
        return {"error": f"vector search failed: {e}",
                "hint": "Is the index built? Run python -m src.vector.build_index"}

    passages = [
        {"text": doc, "title": meta["title"], "source": meta["source"], "distance": round(dist, 3)}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
    if not passages:
        return {"query": query, "passages": [], "note": "No matching passages in the documents."}
    return {"query": query, "passages": passages}


if __name__ == "__main__":
    import json
    print(json.dumps(search_health_docs("How can I lower my risk of type 2 diabetes?"), indent=2)[:1500])
