# src/agent/state.py
"""The state that LangGraph passes between the nodes."""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int
    log: list
