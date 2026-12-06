# Diabetes Risk Assessment Assistant (offline)

An educational LangGraph agent that estimates diabetes risk (ML classifier), explains it with
CDC / WHO / NIDDK documents (ChromaDB), and answers questions about conditions, symptoms, tests and
prevention (Neo4j knowledge graph). The LLM runs locally with Ollama, so after the first setup the
whole project works without internet.

> Educational project. It does not diagnose and must not be used for medical decisions.

## Architecture

![Architecture diagram](docs/architecture.png)

## How it works

- **agent node (LLM)** reads the conversation and tool results, then picks one action:
  call a tool, ask the user for missing information, or give the final answer.
- **tool node** runs the chosen tool and returns JSON (errors are JSON too, so nothing crashes).
- **conditional edge**: tool call -> tool node -> back to the agent; no tool call -> end.
- An iteration counter in the state caps each request at **5 iterations**; on iteration 5 the LLM is
  called without tools and must answer, saying what it found and what is still unresolved.
- One tool call per iteration, so the agent decides again after every tool result.
- The local model (`qwen3:8b`) runs in **thinking mode** (`OLLAMA_THINKING=true`): it plans its steps
  before acting, and that reasoning is written to the log.

| Tool | Store | Answers |
| --- | --- | --- |
| `predict_risk` | logistic regression, `artifacts/model.joblib` | "Am I at risk?" (low / moderate / high + probability) |
| `search_docs` | ChromaDB, `artifacts/chroma_db/` | how / why questions, with source links |
| `graph_query` | Neo4j (from `data/graph/*.csv`) | which tests, symptoms, risk factors, prevention steps |

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download) with a tool-calling model (default `qwen3:8b`)
- Neo4j 5 (Neo4j Desktop or Docker)
- Python packages: all listed in `requirements.txt` (LangGraph, LangChain + Ollama, scikit-learn,
  ChromaDB, the Neo4j driver, Streamlit, pytest)

## First-time setup (needs internet once)
```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Local LLM: install Ollama from https://ollama.com/download, then
ollama pull qwen3:8b                      # weaker laptop: qwen3:4b (set OLLAMA_MODEL in .env)

# Neo4j: Neo4j Desktop (create a local DBMS) or Docker:
docker run -d --name neo4j-diabetes -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/neo4j_password neo4j:5
cp .env.example .env                      # Windows: copy .env.example .env  -> check the values

python -m scripts.download_dataset        # data/raw/diabetes.csv (skip if already there)
python -m scripts.fetch_docs              # data/docs/*.txt (or save the pages by hand)
python -m src.ml.train                    # artifacts/model.joblib
python -m src.vector.build_index          # artifacts/chroma_db/ (downloads the embedding model once)
python -m src.graph.load_graph            # loads data/graph/*.csv into Neo4j (44 nodes, 77 relationships)
python -m scripts.verify_graph            # checks every relationship against its source document
python -m scripts.check_setup             # every line should say OK
pytest -q                                 # tools + agent loop
python -m src.app                         # chat in the terminal
streamlit run streamlit_app.py            # or: chat window in the browser
```

## Every run after that (offline)
```bash
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
docker start neo4j-diabetes               # or press Start in Neo4j Desktop
# make sure Ollama is running (the Ollama app, or: ollama serve)
python -m scripts.check_setup
python -m src.app                         # logs go to logs/run_YYYYMMDD.jsonl
streamlit run streamlit_app.py            # same agent in a browser chat window
```
Rebuild only what changed: documents -> `build_index`, graph CSVs -> `load_graph`, ML code -> `train`.

## Project structure
```
scripts/          download_dataset.py, fetch_docs.py, check_setup.py, verify_graph.py
src/config.py     all paths and settings (read from .env)
src/ml/           train.py, predict.py            (ML tool)
src/vector/       build_index.py, search.py       (ChromaDB tool)
src/graph/        load_graph.py, query.py         (Neo4j tool + setup script)
src/agent/        state.py, nodes.py, graph.py, tools.py, llm.py, prompts.py, logger.py
src/app.py        command-line chat
streamlit_app.py  browser chat window (Streamlit), shows each iteration live
data/             raw dataset, health documents, graph CSVs
artifacts/        saved ML model (model.joblib) and vector database (chroma_db)
docs/             architecture diagram
logs/             test logs (one JSON line per question, with every iteration)
tests/            test_tools_link.py, test_agent_loop.py
```

## Testing
- **Each tool on its own** (`tests/test_tools_link.py`): the ML, ChromaDB and Neo4j tools are called
  directly with valid input, missing input, out-of-range values, unknown names and empty queries.
- **The agent loop** (`tests/test_agent_loop.py`): a scripted fake LLM checks tool chaining, early
  stopping, the 5-iteration limit, one tool per iteration, asking the user, and tool errors.
- Run `pytest -q`. Tests that need Neo4j or the ChromaDB index are skipped, with the command to run,
  if those are not ready.

## Test scenarios and logs
Each scenario was run in the agent (`reset` between scenarios); the full runs, with every iteration's
reasoning, action, tool input and tool output, are in `logs/`.

| # | Question | Shows |
| --- | --- | --- |
| 1 | Glucose 150, BMI 33, age 50. Am I at risk, and which test should I take? | ML then graph, early stop |
| 2 | Am I at risk of diabetes? | asks for missing values |
| 3 | What are the symptoms of type 2 diabetes? | graph query with sources |
| 4 | How can I prevent type 2 diabetes? | two-hop graph query |
| 5 | How should I prepare for a fasting blood sugar test? | document search (RAG) |
| 6 | Which tests diagnose prediabetes, and how do I prepare for them? | graph result shapes the search |
| 7 | Glucose 140, BMI 33, age 45. What if my BMI drops to 28? | what-if comparison |
| 8 | My glucose is 5000, BMI 30, age 40. | invalid input handled |
| 9 | Tell me my risk with glucose 160, BMI 35, age 55, its symptoms, all tests, prevention steps, and explain each one. | 5-iteration limit, found + unresolved |
| 10 | What's the weather today? | out of scope, no tools |
| 11 | My BMI is 36. Which risk factor is that, and how can I reduce it? | ML feature -> graph -> advice |
| 12 | I'm always thirsty and I pee a lot. What could cause this, and which test should I take? | symptom -> condition -> tests |
| 13 | Am I at risk? I'm 52 and my BMI is 31. / My glucose is 145. | asks for one value, remembers the rest |

## Data and design notes
- **ML:** Pima Indians Diabetes Database (768 rows, 8 features). All patients are women aged 21+ of
  Pima heritage, so predictions do not generalise. Zeros in Glucose, BloodPressure, SkinThickness,
  Insulin and BMI mean "not measured" and are imputed with the median. Logistic regression with
  `class_weight="balanced"`, because missing a diabetic patient is worse than a false alarm:
  diabetes recall 0.70, test accuracy 0.73 (accuracy is not the goal of the project).
- **Documents:** 11 public CDC, WHO and NIDDK pages (URLs in `scripts/fetch_docs.py`).
- **Graph:** `data/graph/nodes.csv` and `relationships.csv`, written from those pages. Every
  relationship stores its source document and the exact supporting sentence;
  `python -m scripts.verify_graph` checks them, and 6 relationships are marked as inferences.
- Risk categories (low < 0.3 <= moderate < 0.6 <= high) and input ranges are our own choices,
  not clinical thresholds. The LLM never writes Cypher: it picks one of 8 fixed query templates.

## Known limitations
- With an 8B local model, explanation answers can occasionally add general medical knowledge that is
  not in the retrieved passages. This is reduced by the prompt rules and by an instruction attached
  to every search result; a larger model (e.g. `qwen3:14b`) follows the passages more closely.
- Thinking mode makes each step slower (about 10-30 seconds on a laptop) but is needed for reliable
  multi-step tool use with `qwen3:8b`.
