import json
from typing import Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.graph.query import names_by_type, query_knowledge_graph
from src.ml.predict import predict_diabetes_risk
from src.vector.search import search_health_docs


def _dumps(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)


# ====================================================================== 1. ML tool
PREDICT_DESCRIPTION = """\
Machine-learning model that estimates ONE person's diabetes RISK from their health numbers.
It only returns a risk level. It knows NOTHING about tests, symptoms, causes or prevention.

USE IT WHEN:
- the user gives their own health numbers (glucose, BMI, age, ...), or asks "am I at risk?"
- the user asks a what-if: "what if my BMI drops to 28?" -> call it once for each scenario
  (one call per step), then compare the two results.

DO NOT USE IT for: which test to take, symptoms, risk factors, prevention, or explanations.

INPUT: only numbers the user actually stated. glucose, bmi and age are required.
Never guess a value. If the user gave no numbers, do not call it: ask for glucose, BMI and age.

OUTPUT (JSON): risk_category (low / moderate / high), probability (0-1), inputs_used,
imputed_with_median (optional values that were filled in), note.
If it returns error "missing_required_features", ask the user for the values in "missing".

NEXT: this result does NOT answer questions about tests, symptoms or prevention.
If the user also asked "which test", symptoms, risk factors or prevention -> call graph_query next.
If the user also asked how / why -> call search_docs next."""


class PredictRiskInput(BaseModel):
    glucose: Optional[float] = Field(
        None, description="Blood glucose in mg/dL (2-hour glucose test value), e.g. 150. Required.")
    bmi: Optional[float] = Field(None, description="Body mass index, e.g. 33. Required.")
    age: Optional[float] = Field(None, description="Age in years, e.g. 50. Required.")
    blood_pressure: Optional[float] = Field(
        None, description="Diastolic blood pressure in mm Hg, e.g. 80. Optional: only if the user gave it.")
    pregnancies: Optional[float] = Field(
        None, description="Number of pregnancies, e.g. 2. Optional: only if the user gave it.")
    insulin: Optional[float] = Field(
        None, description="2-hour serum insulin in mu U/ml, e.g. 100. Optional: only if the user gave it.")
    skin_thickness: Optional[float] = Field(
        None, description="Triceps skinfold thickness in mm, e.g. 25. Optional: only if the user gave it.")
    diabetes_pedigree: Optional[float] = Field(
        None, description="Diabetes pedigree (family history) score, 0.05-2.5. Optional: only if the user gave it.")


def _predict_risk(glucose=None, bmi=None, age=None, blood_pressure=None, pregnancies=None,
                  insulin=None, skin_thickness=None, diabetes_pedigree=None) -> str:
    features = {
        "Glucose": glucose, "BMI": bmi, "Age": age, "BloodPressure": blood_pressure,
        "Pregnancies": pregnancies, "Insulin": insulin, "SkinThickness": skin_thickness,
        "DiabetesPedigreeFunction": diabetes_pedigree,
    }
    return _dumps(predict_diabetes_risk({k: v for k, v in features.items() if v is not None}))


predict_risk = StructuredTool.from_function(
    func=_predict_risk, name="predict_risk",
    description=PREDICT_DESCRIPTION, args_schema=PredictRiskInput)


# ====================================================================== 2. Vector tool
SEARCH_DESCRIPTION = """\
Searches health documents from the CDC, WHO and NIDDK and returns the 3 most relevant passages
(text + document title + source URL). Use it for answers that need EXPLANATION in words.

USE IT WHEN the user asks HOW, WHY or for ADVICE:
- "How should I prepare for a fasting blood sugar test?" -> query "prepare for fasting blood sugar test"
- "Why does being overweight raise diabetes risk?"       -> query "overweight risk type 2 diabetes"
- "What does an A1C of 6% mean?"                          -> query "A1C result prediabetes range"
- "How do I prepare for these tests?" after graph_query returned test names
                                                          -> query with those test names

DO NOT USE IT for: the user's own risk (use predict_risk), or a plain LIST of tests, symptoms,
risk factors or prevention steps (use graph_query: it is exact and faster).

INPUT: a short English search query, 3-10 words, containing the key terms.
OUTPUT (JSON): passages: list of {text, title, source, distance}.
Use only facts that are written in the passages, and name the title of each passage you use."""


class SearchDocsInput(BaseModel):
    query: str = Field(description="Short English search query with the key terms, "
                                   "e.g. 'prepare for fasting blood sugar test'.")


# def _search_docs(query: str) -> str:
#     return _dumps(search_health_docs(query))

def _search_docs(query: str) -> str:
    result = search_health_docs(query)
    if result.get("passages"):
        # A reminder right next to the passages, where the LLM reads it just before answering.
        result["instruction"] = ("Answer only with what these passages say. If they do not answer "
                                 "the question, say: The documents I have don't cover this.")
    return _dumps(result)


search_docs = StructuredTool.from_function(
    func=_search_docs, name="search_docs",
    description=SEARCH_DESCRIPTION, args_schema=SearchDocsInput)


# ====================================================================== 3. Graph tool
QueryType = Literal["tests", "symptoms", "risk_factors", "progresses_to", "prevention_for_condition",
                    "causes_of_symptom", "prevention_for_risk_factor", "risk_factor_for_feature"]

GRAPH_DESCRIPTION = """\
Looks up exact FACTS in the diabetes knowledge graph (built from CDC / NIDDK / WHO pages):
which TESTS diagnose a condition, its SYMPTOMS, its RISK FACTORS, how to PREVENT it, and which
conditions cause a symptom. Returns short exact lists; every fact comes with its source document.

USE IT WHEN the user asks WHICH or WHAT:
  "Which test should I take?"               -> query_type="tests",                      name="Type 2 Diabetes"
  "Which tests diagnose prediabetes?"       -> query_type="tests",                      name="Prediabetes"
  "What are the symptoms of diabetes?"      -> query_type="symptoms",                   name="Type 2 Diabetes"
  "What raises my risk of diabetes?"        -> query_type="risk_factors",               name="Type 2 Diabetes"
  "How can I prevent type 2 diabetes?"      -> query_type="prevention_for_condition",   name="Type 2 Diabetes"
  "I'm always thirsty, what could it be?"   -> query_type="causes_of_symptom",          name="Increased thirst"
  "How do I lower my blood pressure risk?"  -> query_type="prevention_for_risk_factor", name="High blood pressure"
  "What can prediabetes turn into?"         -> query_type="progresses_to",              name="Prediabetes"
  "My BMI is high - what risk is that?"     -> query_type="risk_factor_for_feature",    name="BMI"
If the user names no condition, use name="Type 2 Diabetes".
After predict_risk, if the user also asked which test to take, call this with query_type="tests".

DO NOT USE IT for: the user's own risk (use predict_risk) or how/why explanations (use search_docs).

NAME must be exactly one of these (common synonyms also work):
{names}

OUTPUT (JSON): results: list of {{result, detail, source_doc}}. Mention only these results and
name their source_doc. If it returns an error with valid_names, retry with one of those names."""


class GraphQueryInput(BaseModel):
    query_type: QueryType = Field(
        description="What to look up. tests / symptoms / risk_factors / progresses_to / "
                    "prevention_for_condition need a Condition as name; causes_of_symptom needs a "
                    "Symptom; prevention_for_risk_factor needs a RiskFactor; risk_factor_for_feature "
                    "needs an ML feature (Glucose, BMI, Age, BloodPressure, DiabetesPedigreeFunction).")
    name: str = Field(description="The starting point, exactly as written in the tool's name list, "
                                  "e.g. 'Type 2 Diabetes'.")


def _graph_query(query_type: str, name: str) -> str:
    return _dumps(query_knowledge_graph(query_type, name))


def make_graph_tool() -> StructuredTool:
    """Built at startup so the description carries the live list of node names."""
    try:
        names = names_by_type()
        names_text = "\n".join(f"  {label}: {', '.join(items)}" for label, items in names.items())
    except Exception:
        names_text = "  (Neo4j is not reachable right now; calls will return an error)"
    return StructuredTool.from_function(
        func=_graph_query, name="graph_query",
        description=GRAPH_DESCRIPTION.format(names=names_text), args_schema=GraphQueryInput)


def get_tools() -> list:
    return [predict_risk, search_docs, make_graph_tool()]
