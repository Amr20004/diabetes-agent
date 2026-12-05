import csv
from neo4j import GraphDatabase
from src.config import GRAPH_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

LABELS = {"Condition", "RiskFactor", "Symptom", "Test", "Prevention"}
RELATIONSHIPS = {"INCREASES_RISK_OF", "CAN_PROGRESS_TO", "HAS_SYMPTOM", "DIAGNOSED_BY", "REDUCES"}


def read_csv(name):
    with open(GRAPH_DIR / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    nodes = read_csv("nodes.csv")
    rels = read_csv("relationships.csv")
    names = {n["name"] for n in nodes}

    for n in nodes:
        if n["type"] not in LABELS:
            raise ValueError(f"Unknown node type {n['type']!r} for {n['name']!r}")
    for r in rels:
        if r["relationship"] not in RELATIONSHIPS:
            raise ValueError(f"Unknown relationship {r['relationship']!r}")
        for end in (r["source"], r["target"]):
            if end not in names:
                raise ValueError(f"Relationship uses unknown node {end!r}")

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")            
        for label in LABELS:
            session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE")

        for n in nodes:
            session.run(
                f"MERGE (x:{n['type']} {{name: $name}}) "
                "SET x.aliases = $aliases, x.ml_feature = $ml_feature, "
                "    x.detail = $detail, x.source = $source, x.basis = $basis",
                name=n["name"],
                aliases=[a.strip().lower() for a in n["aliases"].split("|") if a.strip()],
                ml_feature=n.get("ml_feature") or None,
                detail=n.get("detail") or None,
                source=n.get("source") or None,
                basis=n.get("basis") or None,
            )

        for r in rels:
            session.run(
                f"MATCH (a {{name: $source}}), (b {{name: $target}}) "
                f"MERGE (a)-[rel:{r['relationship']}]->(b) "
                "SET rel.doc = $doc, rel.evidence = $evidence, rel.basis = $basis",
                source=r["source"], target=r["target"],
                doc=r.get("doc") or None, evidence=r.get("evidence") or None, basis=r.get("basis") or None,
            )

        counts = session.run(
            "MATCH (n) WITH count(n) AS nodes "
            "MATCH ()-[r]->() RETURN nodes, count(r) AS relationships").single()
    driver.close()
    print(f"Loaded {counts['nodes']} nodes and {counts['relationships']} relationships into Neo4j.")
    print("Open http://localhost:7474 and run:  MATCH (n)-[r]->(m) RETURN n, r, m")


if __name__ == "__main__":
    main()
