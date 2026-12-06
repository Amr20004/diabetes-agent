"""
Plain tool tests: import the three agent tools and run each one with 3 inputs.
No LLM and no agent loop - every tool is called directly, the way the agent would call it.

Run from the project folder (Neo4j must be running for graph_query):
    python -m scripts.run_tool_tests
"""
import json

from src.agent.tools import make_graph_tool, predict_risk, search_docs

graph_query = make_graph_tool()


# Each case: (what we are testing, input to the tool, check that the output must pass)
PREDICT_CASES = [
    ("High-risk patient (all main values given)",
     {"glucose": 180, "bmi": 38, "age": 55, "blood_pressure": 85, "pregnancies": 3},
     lambda r: r.get("risk_category") == "high" and 0 <= r["probability"] <= 1),

    ("Low-risk patient (only the 3 required values)",
     {"glucose": 85, "bmi": 22, "age": 25},
     lambda r: r.get("risk_category") == "low" and 0 <= r["probability"] <= 1),

    ("Missing required values (no glucose, no age) -> error, no crash",
     {"bmi": 30},
     lambda r: r.get("error") == "missing_required_features"),
]

SEARCH_CASES = [
    ("Question about prevention",
     {"query": "How can I prevent type 2 diabetes?"},
     lambda r: len(r.get("passages", [])) > 0),

    ("Question about the A1C test",
     {"query": "What does an A1C test measure?"},
     lambda r: len(r.get("passages", [])) > 0),

    ("Empty query -> error, no crash",
     {"query": ""},
     lambda r: "error" in r),
]

GRAPH_CASES = [
    ("Tests for a condition, written as an alias ('type 2')",
     {"query_type": "tests", "name": "type 2"},
     lambda r: len(r.get("results", [])) > 0),

    ("Symptom to condition ('Increased thirst')",
     {"query_type": "causes_of_symptom", "name": "Increased thirst"},
     lambda r: len(r.get("results", [])) > 0),

    ("Unknown name ('sugar disease') -> error with the list of valid names",
     {"query_type": "tests", "name": "sugar disease"},
     lambda r: "error" in r and isinstance(r.get("valid_names"), dict)),
]


def run_cases(tool, cases):
    passed = 0
    print("\n" + "=" * 70)
    print(f"TOOL: {tool.name}")
    print("=" * 70)
    for number, (title, tool_input, check) in enumerate(cases, start=1):
        print(f"\nCase {number}: {title}")
        print(f"  Input : {tool_input}")
        try:
            output = tool.invoke(tool_input)
            result = json.loads(output)
            ok = check(result)
        except Exception as exc:          # the tool itself crashed
            result, ok = {"crash": str(exc)}, False
        print("  Output:", json.dumps(result, indent=2, ensure_ascii=False)[:800].replace("\n", "\n          "))
        print(f"  Result: {'PASS' if ok else 'FAIL'}")
        passed += ok
    print(f"\n{tool.name}: {passed}/{len(cases)} passed")
    return passed


if __name__ == "__main__":
    total = (run_cases(predict_risk, PREDICT_CASES)
             + run_cases(search_docs, SEARCH_CASES)
             + run_cases(graph_query, GRAPH_CASES))
    count = len(PREDICT_CASES) + len(SEARCH_CASES) + len(GRAPH_CASES)
    print("\n" + "=" * 70)
    print(f"TOTAL: {total}/{count} tool tests passed")
    print("=" * 70)
