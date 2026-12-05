# scripts/verify_graph.py
"""Check that every relationship in data/graph/relationships.csv is backed by its document.

Run: python -m scripts.verify_graph
For each row, the 'evidence' text (parts separated by " ... ") must appear in the data/docs file
whose TITLE matches the row's 'doc' column. Rows marked basis=derived are reasonable inferences
from that sentence rather than word-for-word statements; they are listed at the end.
"""
import csv
import re

from src.config import DOCS_DIR, GRAPH_DIR


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip()


def load_docs() -> dict:
    docs = {}
    for path in DOCS_DIR.glob("*.txt"):
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > 2 and lines[1].startswith("TITLE:"):
            docs[lines[1].removeprefix("TITLE:").strip()] = normalise(" ".join(lines[2:]))
    return docs


def main():
    docs = load_docs()
    with open(GRAPH_DIR / "relationships.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    problems, derived = [], []
    for i, r in enumerate(rows, start=2):           # line 1 is the header
        label = f"line {i}: {r['source']} -{r['relationship']}-> {r['target']}"
        text = docs.get(r.get("doc", ""))
        if text is None:
            problems.append(f"{label}\n    document not found in data/docs: {r.get('doc')!r}")
            continue
        for part in r.get("evidence", "").split(" ... "):
            if normalise(part).strip(": ") not in text:
                problems.append(f"{label}\n    quote not found in {r['doc']}: {part!r}")
        if r.get("basis") == "derived":
            derived.append(label)

    print(f"Checked {len(rows)} relationships against {len(docs)} documents.")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join(problems))
    else:
        print("Every relationship's evidence was found in its document.")
    print(f"\n{len(derived)} derived relationship(s) (inferred from the quoted sentence):")
    print("\n".join(f"  {d}" for d in derived))


if __name__ == "__main__":
    main()
