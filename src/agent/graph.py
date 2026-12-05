from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agent.logger import message_text
from src.agent.nodes import make_agent_node, make_router, make_tool_node
from src.agent.state import AgentState
from src.config import MAX_ITERATIONS


def build_agent(llm=None, tools=None, max_iterations: int = MAX_ITERATIONS):
    """Return the compiled app. llm and tools can be passed in for tests."""
    if llm is None:
        from src.agent.llm import get_llm
        llm = get_llm()
    if tools is None:
        from src.agent.tools import get_tools
        tools = get_tools()

    graph = StateGraph(AgentState)
    graph.add_node("agent", make_agent_node(llm, tools, max_iterations))
    graph.add_node("tools", make_tool_node(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", make_router(max_iterations), {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def ask(app, history: list, question: str):
    """Run one user request. Returns (answer_text, new_history, log)."""
    result = app.invoke({"messages": history + [HumanMessage(question)], "iteration": 0, "log": []})
    answer = message_text(result["messages"][-1])
    return answer, result["messages"], result["log"]


if __name__ == "__main__":
    from src.agent.tools import get_tools
    class _NoLLM:
        def bind_tools(self, tools, **kwargs):
            return self

    print(build_agent(llm=_NoLLM(), tools=get_tools()).get_graph().draw_mermaid())
