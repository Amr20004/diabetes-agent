import chromadb
from chromadb.config import Settings

from src.config import CHROMA_COLLECTION, CHROMA_DIR, DOCS_DIR

CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 100   # characters shared with the previous chunk


def read_doc(path):
    """Return (source_url, title, body) from a file with SOURCE/TITLE header lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or not lines[0].startswith("SOURCE:") or not lines[1].startswith("TITLE:"):
        raise ValueError(f"{path.name}: first two lines must be 'SOURCE: ...' and 'TITLE: ...'")
    source = lines[0].removeprefix("SOURCE:").strip()
    title = lines[1].removeprefix("TITLE:").strip()
    body = "\n".join(lines[2:]).strip()
    return source, title, body


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks, preferring to cut at a line break."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)   # a line break in the second half
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def get_collection(reset=False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR),
                                       settings=Settings(anonymized_telemetry=False))   # stay offline
    if reset:
        try:
            client.delete_collection(CHROMA_COLLECTION)   # rebuild from scratch every run
        except Exception:
            pass
    return client.get_or_create_collection(CHROMA_COLLECTION)


def main():
    files = sorted(DOCS_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {DOCS_DIR}. Run python -m scripts.fetch_docs first.")

    collection = get_collection(reset=True)
    total = 0
    for path in files:
        source, title, body = read_doc(path)
        chunks = chunk_text(body)
        collection.add(
            ids=[f"{path.stem}-{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": source, "title": title, "chunk": i} for i in range(len(chunks))],
        )
        total += len(chunks)
        print(f"{path.name}: {len(chunks)} chunks")
    print(f"Indexed {total} chunks from {len(files)} files into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
