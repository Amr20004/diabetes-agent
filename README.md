# Diabetes Risk Assessment Assistant (offline)

An educational LangGraph agent that estimates diabetes risk (ML classifier), explains it with
CDC / WHO / NIDDK documents (ChromaDB), and answers questions about conditions, symptoms, tests and
prevention (Neo4j knowledge graph). The LLM runs locally with Ollama, so after the first setup the
whole project works without internet.

> Educational project. It does not diagnose and must not be used for medical decisions.

## How it works

- **agent node (LLM)** reads the conversation and tool results, then picks one action:
  call a tool, ask the user for missing information, or give the final answer.
- **tool node** runs the chosen tool and returns JSON (errors are JSON too, so nothing crashes).
- **conditional edge**: tool call -> tool node -> back to the agent; no tool call -> end.
- An iteration counter in the state caps each request at **5 iterations**; on iteration 5 the LLM is
  called without tools and must answer, saying what is still unresolved.

| Tool | Store | Answers |
| --- | --- | --- |
| `predict_risk` | logistic regression, `artifacts/model.joblib` | "Am I at risk?" (low / moderate / high + probability) |
| `search_docs` | ChromaDB, `artifacts/chroma_db/` | how / why questions, with source links |
| `graph_query` | Neo4j (from `data/graph/*.csv`) | which tests, symptoms, risk factors, prevention steps |



## installation from the requirement.txt
# Agent
langgraph>=0.2
langchain-core>=0.3
langchain-ollama>=0.3        
python-dotenv>=1.0
# Tools
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
joblib>=1.3
chromadb>=0.5
neo4j>=5.20
# One-time data download
requests>=2.31
beautifulsoup4>=4.12
# Tests
pytest>=8.0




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
python -m src.graph.load_graph            # loads data/graph/*.csv into Neo4j
python -m scripts.check_setup             # every line should say OK
pytest -q                                 # tools + agent loop
python -m src.app                         # chat
streamlit run streamlit_app.py
```



## Every run after that (offline)
```bash
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
docker start neo4j-diabetes               # or press Start in Neo4j Desktop
# make sure Ollama is running (the Ollama app, or: ollama serve)
python -m scripts.check_setup
python -m src.app                         # logs go to logs/run_YYYYMMDD.jsonl
streamlit run streamlit_app.py
```
Rebuild only what changed: documents -> `build_index`, graph CSVs -> `load_graph`, ML code -> `train`.




## Project structure
```
scripts/      download_dataset.py, fetch_docs.py, check_setup.py
src/config.py all paths and settings (read from .env)
src/ml/       train.py, predict.py            (ML tool)
src/vector/   build_index.py, search.py       (ChromaDB tool)
src/graph/    load_graph.py, query.py         (Neo4j tool)
src/agent/    state.py, nodes.py, graph.py, tools.py, llm.py, prompts.py, logger.py
src/app.py    command-line chat
data/         raw dataset, health documents, graph CSVs
artifacts/.   chromadb, ml model
streamlit_app.py  browser chat window (Streamlit), shows each iteration live
```

## Data and design notes
- **ML:** Pima Indians Diabetes Database (768 rows, 8 features). All patients are women aged 21+ of
  Pima heritage, so predictions do not generalise. Zeros in Glucose, BloodPressure, SkinThickness,
  Insulin and BMI mean "not measured" and are imputed with the median. Test accuracy is about 0.71
  (accuracy is not the goal of the project).
- **Documents:** public CDC, WHO and NIDDK pages (URLs in `scripts/fetch_docs.py`).
- **Graph:** `data/graph/nodes.csv` and `relationships.csv`, written from the CDC pages.
- Risk categories (low < 0.3 <= moderate < 0.6 <= high) and input ranges are our own choices,
  not clinical thresholds. The LLM never writes Cypher: it picks one of 8 fixed query templates.


## test cases 
- Glucose 150, BMI 33, age 50. Am I at risk, and which test should I take?
- Am I at risk of diabetes?
- What are the symptoms of type 2 diabetes?
- How can I prevent type 2 diabetes?
- How should I prepare for a fasting blood sugar test?
- Which tests diagnose prediabetes, and how do I prepare for them?
- Glucose 140, BMI 33, age 45. What if my BMI drops to 28?
- My glucose is 5000, BMI 30, age 40.
- Tell me my risk with glucose 160, BMI 35, age 55, its symptoms, all tests, prevention steps, and explain each one.
- What's the weather today?
- My BMI is 36. Which risk factor is that, and how can I reduce it?
- I'm always thirsty and I pee a lot. What could cause this, and which test should I take?
- Am I at risk? I'm 52 and my BMI is 31.      My glucose is 145.
