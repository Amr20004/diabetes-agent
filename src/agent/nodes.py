import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END

from src.agent.logger import log_decision, log_tool, message_text
from src.agent.prompts import FINAL_ITERATION_PROMPT, FINAL_RETRY_PROMPT, LIMIT_FALLBACK, SYSTEM_PROMPT
from src.agent.state import AgentState


def wanted_tool(response):
    """Name of the tool the LLM tried to call (a real call, or one written as text), else None."""
    calls = getattr(response, "tool_calls", None)
    if calls:
        return calls[0]["name"]
    text = message_text(response)
    if "<tool_call>" in text:
        match = re.search(r'"name"\s*:\s*"([\w-]+)"', text)
        return match.group(1) if match else "a tool"
    return None


def keep_one_tool_call(response):
    calls = getattr(response, "tool_calls", None) or []
    if len(calls) <= 1:
        return response
    print(f"    (LLM asked for {len(calls)} tools at once; running only the first this iteration)")
    return AIMessage(content=response.content, tool_calls=[calls[0]],
                     additional_kwargs=response.additional_kwargs)   


def make_agent_node(llm, tools, max_iterations):
    llm_with_tools = llm.bind_tools(tools)

    def final_answer(messages):
        messages = messages + [HumanMessage(FINAL_ITERATION_PROMPT)]
        response = llm.invoke(messages)
        tool = wanted_tool(response)
        if tool:
            response = llm.invoke(messages + [HumanMessage(FINAL_RETRY_PROMPT.format(tool=tool))])
            if wanted_tool(response):                    
                response = AIMessage(content=LIMIT_FALLBACK.format(tool=tool))
        return response

    def agent_node(state: AgentState):
        iteration = state["iteration"] + 1
        messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        if iteration >= max_iterations:
            response = final_answer(messages)
        else:
            response = llm_with_tools.invoke(messages)
            response = keep_one_tool_call(response)
        entry = log_decision(iteration, response)
        return {"messages": [response], "iteration": iteration, "log": state["log"] + [entry]}

    return agent_node


def make_tool_node(tools):
    tools_by_name = {t.name: t for t in tools}

    def tool_node(state: AgentState):
        last = state["messages"][-1]
        results, entries = [], []
        for call in last.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                result = json.dumps({"error": f"unknown tool {call['name']!r}",
                                     "valid_tools": list(tools_by_name)})
            else:
                try:
                    result = tool.invoke(call["args"])
                except Exception as e:                    
                    result = json.dumps({"error": f"{type(e).__name__}: {e}"[:500]})
            if not isinstance(result, str):
                result = json.dumps(result, default=str)
            entries.append(log_tool(state["iteration"], call, result))
            results.append(ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
        return {"messages": results, "log": state["log"] + entries}

    return tool_node


def make_router(max_iterations):
    def route(state: AgentState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state["iteration"] < max_iterations:
            return "tools"
        return END

    return route
