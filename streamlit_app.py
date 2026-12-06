# streamlit_app.py
"""Chat window for the diabetes agent (Streamlit). Same agent and same logs as src/app.py.

Run from the project root:  streamlit run streamlit_app.py
"""
import json

import streamlit as st
from langchain_core.messages import HumanMessage

from src.agent.graph import build_agent
from src.agent.logger import message_text, save_log
from src.config import MAX_ITERATIONS, MODEL_PATH, OLLAMA_MODEL, OLLAMA_THINKING

EXAMPLES = [
    "Glucose 150, BMI 33, age 50. Am I at risk, and which test should I take?",
    "What are the symptoms of type 2 diabetes?",
    "How can I prevent type 2 diabetes?",
    "Which tests diagnose prediabetes, and how do I prepare for them?",
    "My BMI is 36. Which risk factor is that, and how can I reduce it?",
]

st.set_page_config(page_title="Diabetes Risk Assistant", page_icon="🩺", layout="centered")


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Starting the agent...")
def get_agent():
    """Build the LangGraph agent once per server (LLM + 3 tools)."""
    return build_agent()


@st.cache_data(ttl=30, show_spinner=False)
def system_status():
    """Same checks as scripts/check_setup.py, without printing."""
    from scripts.check_setup import chroma_count, neo4j_count, ollama_status
    running, pulled = ollama_status()
    return {
        "ollama": running and pulled,
        "nodes": neo4j_count(),
        "chunks": chroma_count(),
        "model": MODEL_PATH.exists(),
    }


# ------------------------------------------------------------------ session state
if "history" not in st.session_state:
    st.session_state.history = []     # LangChain messages: the agent's memory of this conversation
    st.session_state.chat = []        # what the page shows: {"role", "content", "log"}


def new_conversation():
    st.session_state.history = []
    st.session_state.chat = []


# ------------------------------------------------------------------ how one log entry is shown
def show_step(entry):
    if entry["action"] == "tool_result":
        st.markdown(f"↳ **{entry['tool']}** returned:")
        st.json(entry["output"], expanded=False)
        return
    action = {"call_tool": "calls a tool",
              "final_answer_or_question": "writes the answer"}.get(entry["action"], entry["action"])
    st.markdown(f"**Iteration {entry['iteration']} of {MAX_ITERATIONS}** · {action}")
    if entry.get("reasoning"):
        st.caption(f"Reasoning: {entry['reasoning']}")
    for c in entry.get("tool_calls", []):
        st.code(f"{c['tool']}({json.dumps(c['input'], ensure_ascii=False)})", language="python")


def show_steps_panel(log):
    iterations = max((e["iteration"] for e in log), default=0)
    with st.expander(f"Agent steps · {iterations} of {MAX_ITERATIONS} iterations"):
        for entry in log:
            show_step(entry)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🩺 Diabetes Risk Assistant")
    st.caption("Educational only, not medical advice. Runs fully offline on this computer.")

    st.subheader("System status")
    status = system_status()
    st.markdown(
        f"{'✅' if status['ollama'] else '❌'} Local LLM: `{OLLAMA_MODEL}`"
        f"{' (thinking on)' if OLLAMA_THINKING else ''}  \n"
        f"{'✅' if status['model'] else '❌'} ML model  \n"
        f"{'✅' if status['chunks'] else '❌'} ChromaDB: {status['chunks']} chunks  \n"
        f"{'✅' if status['nodes'] else '❌'} Neo4j graph: {status['nodes']} nodes"
    )
    if not all([status["ollama"], status["model"], status["chunks"], status["nodes"]]):
        st.warning("Something is not ready. Run `python -m scripts.check_setup` in the terminal.")
    if st.button("Refresh status", use_container_width=True):
        system_status.clear()
        st.rerun()

    st.subheader("Try a question")
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.pending = example

    st.divider()
    st.button("New conversation", on_click=new_conversation, type="primary", use_container_width=True)


# ------------------------------------------------------------------ main chat
st.title("Diabetes Risk Assistant")
if not st.session_state.chat:
    st.markdown(
        "Ask about your **diabetes risk** (give glucose, BMI and age), **symptoms**, **tests** or "
        "**prevention**. The agent decides which tools to use: an ML risk model, CDC/WHO/NIDDK "
        "documents (ChromaDB) and a knowledge graph (Neo4j), up to 5 iterations per question."
    )

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("log"):
            show_steps_panel(msg["log"])

question = st.chat_input("Ask a question about diabetes...") or st.session_state.pop("pending", None)

if question:
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        inputs = {"messages": st.session_state.history + [HumanMessage(question)], "iteration": 0, "log": []}
        final_state, shown = None, 0
        try:
            with st.status("Thinking...", expanded=True) as box:
                # stream_mode="values": the full state after every node, so steps appear live
                for state in get_agent().stream(inputs, stream_mode="values"):
                    final_state = state
                    for entry in state["log"][shown:]:
                        show_step(entry)
                        if entry["action"] != "tool_result":
                            box.update(label=f"Iteration {entry['iteration']} of {MAX_ITERATIONS}...")
                    shown = len(state["log"])
                iterations = max((e["iteration"] for e in final_state["log"]), default=0)
                box.update(label=f"Done in {iterations} of {MAX_ITERATIONS} iterations",
                           state="complete", expanded=False)
        except Exception as e:      # e.g. Ollama or Neo4j not running
            st.error(f"The agent failed: {e}")
            st.info("Check that Ollama and Neo4j are running, then press 'Refresh status'.")
            st.stop()

        answer = message_text(final_state["messages"][-1])
        st.markdown(answer)

    st.session_state.history = final_state["messages"]
    st.session_state.chat.append({"role": "assistant", "content": answer, "log": final_state["log"]})
    save_log(question, final_state["log"], answer)
