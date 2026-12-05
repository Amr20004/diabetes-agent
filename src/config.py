# src/config.py
"""Shared settings for the agent and the three tools. Values come from .env when present."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# ---------- Data (used by the tools' build scripts)
DATASET_PATH = ROOT / "data" / "raw" / "diabetes.csv"
DOCS_DIR = ROOT / "data" / "docs"
GRAPH_DIR = ROOT / "data" / "graph"

# ---------- Saved artifacts
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
CHROMA_DIR = ARTIFACTS_DIR / "chroma_db"
CHROMA_COLLECTION = "health_docs"
LOG_DIR = ROOT / "logs"

# ---------- Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

# ---------- Local LLM (Ollama)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
# "Thinking" mode: the model plans before it acts (better tool use, slower). true / false
OLLAMA_THINKING = os.getenv("OLLAMA_THINKING", "false").strip().lower() == "true"

# ---------- Agent
MAX_ITERATIONS = 5
