from functools import lru_cache
from typing import Literal
from neo4j import GraphDatabase
from src.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


def _match(var: str) -> str:
    """Match a node by exact name or by any alias, ignoring upper/lower case."""
    return f"(toLower({var}.name) = toLower($name) OR toLower($name) IN coalesce({var}.aliases, []))"


QUERIES = {
    "tests": (
        f"MATCH (c:Condition)-[rel:DIAGNOSED_BY]->(t:Test) WHERE {_match('c')} "
        "RETURN c.name AS start, t.name AS result, t.detail AS detail, rel.doc AS source_doc ORDER BY result"),
    "symptoms": (
        f"MATCH (c:Condition)-[rel:HAS_SYMPTOM]->(s:Symptom) WHERE {_match('c')} "
        "RETURN c.name AS start, s.name AS result, rel.doc AS source_doc ORDER BY result"),
    "risk_factors": (
        f"MATCH (r:RiskFactor)-[rel:INCREASES_RISK_OF]->(c:Condition) WHERE {_match('c')} "
        "RETURN c.name AS start, r.name AS result, r.ml_feature AS ml_feature, r.detail AS detail, "
        "rel.doc AS source_doc, rel.basis AS basis "
        "ORDER BY result"),
    "progresses_to": (
        f"MATCH (c:Condition)-[rel:CAN_PROGRESS_TO]->(d:Condition) WHERE {_match('c')} "
        "RETURN c.name AS start, d.name AS result, rel.evidence AS evidence, rel.doc AS source_doc"),
    "prevention_for_condition": (   # two hops: Prevention -> RiskFactor -> Condition
        "MATCH (p:Prevention)-[:REDUCES]->(r:RiskFactor)-[:INCREASES_RISK_OF]->(c:Condition) "
        f"WHERE {_match('c')} "
        "RETURN c.name AS start, p.name AS result, collect(DISTINCT r.name) AS reduces, "
        "p.detail AS detail ORDER BY result"),
    # start: Symptom
    "causes_of_symptom": (
        f"MATCH (c:Condition)-[rel:HAS_SYMPTOM]->(s:Symptom) WHERE {_match('s')} "
        "RETURN s.name AS start, c.name AS result, rel.doc AS source_doc ORDER BY result"),
    # start: RiskFactor
    "prevention_for_risk_factor": (
        f"MATCH (p:Prevention)-[rel:REDUCES]->(r:RiskFactor) WHERE {_match('r')} "
        "RETURN r.name AS start, p.name AS result, p.detail AS detail, rel.doc AS source_doc, "
        "rel.basis AS basis ORDER BY result"),
    "risk_factor_for_feature": (    # links an ML feature name (e.g. "BMI") to the graph
        "MATCH (r:RiskFactor)-[:INCREASES_RISK_OF]->(c:Condition) "
        "WHERE toLower(r.ml_feature) = toLower($name) "
        "RETURN r.ml_feature AS start, r.name AS result, collect(c.name) AS raises_risk_of"),
}

QueryType = Literal["tests", "symptoms", "risk_factors", "progresses_to", "prevention_for_condition",
                    "causes_of_symptom", "prevention_for_risk_factor", "risk_factor_for_feature"]
assert set(QueryType.__args__) == set(QUERIES), "QueryType and QUERIES must list the same keys"


@lru_cache(maxsize=1)
def _driver():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def _run(cypher: str, **params) -> list[dict]:
    with _driver().session() as session:
        return session.run(cypher, **params).data()


@lru_cache(maxsize=1)
def names_by_type() -> dict:
    """{'Condition': [...], 'RiskFactor': [...], ...} read live from the graph."""
    rows = _run("MATCH (n) RETURN labels(n)[0] AS type, n.name AS name ORDER BY type, name")
    grouped = {}
    for row in rows:
        grouped.setdefault(row["type"], []).append(row["name"])
    return grouped


def query_knowledge_graph(query_type: str, name: str) -> dict:
    if query_type not in QUERIES:
        return {"error": f"unknown query_type {query_type!r}", "valid_query_types": list(QUERIES)}
    if not isinstance(name, str) or not name.strip():
        return {"error": "name must be a non-empty string"}
    try:
        rows = _run(QUERIES[query_type], name=name.strip())
    except Exception as e:
        return {"error": f"graph query failed: {e}", "hint": "Is Neo4j running and loaded?"}
    if not rows:
        # The name may be a real node that simply has no links of this kind
        # (e.g. gestational diabetes usually has no symptoms): say so instead of reporting an error.
        try:
            found = _run(f"MATCH (n) WHERE {_match('n')} "
                         "RETURN n.name AS name, labels(n)[0] AS type, n.detail AS detail LIMIT 1",
                         name=name.strip())
        except Exception:
            found = []
        if found:
            node = found[0]
            return {"query_type": query_type, "name": node["name"], "results": [],
                    "note": f"{node['name']} ({node['type']}) has no '{query_type}' links in the graph.",
                    "detail": node["detail"]}
        try:
            valid = names_by_type()
        except Exception:
            valid = "unavailable"
        return {"error": f"nothing found for {name!r} with query_type {query_type!r}",
                "hint": "Retry with an exact name from valid_names that fits this query_type.",
                "valid_names": valid}
    return {"query_type": query_type, "name": name, "results": rows}


if __name__ == "__main__":
    import json
    print(json.dumps(query_knowledge_graph("tests", "type 2"), indent=2))
    print(json.dumps(query_knowledge_graph("causes_of_symptom", "always thirsty"), indent=2))
    print(json.dumps(query_knowledge_graph("tests", "sugar disease"), indent=2))
