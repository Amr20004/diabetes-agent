# src/agent/llm.py
"""Create the local chat model (Ollama). Everything runs on this computer, no internet needed."""
from langchain_ollama import ChatOllama

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_NUM_CTX, OLLAMA_THINKING


def get_llm():
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,             
        num_ctx=OLLAMA_NUM_CTX,     
        reasoning=OLLAMA_THINKING,
    )
