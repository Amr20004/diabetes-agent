# scripts/check_setup.py
"""Check that everything the agent needs is ready, without any internet.

Run: python -m scripts.check_setup
Each line prints OK or a FIX with the command to run.
"""
import json
import urllib.request

from src.config import (CHROMA_COLLECTION, CHROMA_DIR, DATASET_PATH, DOCS_DIR, MODEL_PATH,
                        OLLAMA_BASE_URL, OLLAMA_MODEL)


def check(name, ok, fix):
    print(f"[{'OK ' if ok else 'FIX'}] {name}" + ("" if ok else f"\n      -> {fix}"))
    return ok


def ollama_status():
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=3) as r:
            models = [m["name"] for m in json.load(r)["models"]]
    except Exception:
        return False, False
    wanted = OLLAMA_MODEL if ":" in OLLAMA_MODEL else OLLAMA_MODEL + ":latest"
    return True, wanted in models


def chroma_count():
    if not (CHROMA_DIR / "chroma.sqlite3").exists():     # do not create an empty database by checking
        return 0
    try:
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
        return client.get_collection(CHROMA_COLLECTION).count()
    except Exception:
        return 0


def neo4j_count():
    try:
        from src.graph.query import names_by_type
        return sum(len(v) for v in names_by_type().values())
    except Exception:
        return 0


def main():
    results = []
    running, pulled = ollama_status()
    results.append(check("Ollama is running", running, "start the Ollama app (or run: ollama serve)"))
    results.append(check(f"Ollama model {OLLAMA_MODEL} is downloaded", pulled,
                         f"run once with internet: ollama pull {OLLAMA_MODEL}"))
    results.append(check("Dataset data/raw/diabetes.csv", DATASET_PATH.exists(),
                         "python -m scripts.download_dataset (or download it by hand)"))
    n_docs = len(list(DOCS_DIR.glob("*.txt")))
    results.append(check(f"Health documents in data/docs ({n_docs} files)", n_docs > 0,
                         "python -m scripts.fetch_docs (or save the pages by hand)"))
    results.append(check("ML model artifacts/model.joblib", MODEL_PATH.exists(), "python -m src.ml.train"))
    n_chunks = chroma_count()
    results.append(check(f"ChromaDB index ({n_chunks} chunks)", n_chunks > 0, "python -m src.vector.build_index"))
    n_nodes = neo4j_count()
    results.append(check(f"Neo4j graph ({n_nodes} nodes)", n_nodes > 0,
                         "start Neo4j, then: python -m src.graph.load_graph"))
    print("\nAll set: python -m src.app" if all(results) else "\nFix the lines marked FIX, then run this again.")


if __name__ == "__main__":
    main()
