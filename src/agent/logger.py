import json
import re
from datetime import datetime

from src.config import LOG_DIR


def message_text(message) -> str:
    """Text of an LLM message (some providers return a list of content parts)."""
    content = getattr(message, "content", "") or ""
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    return content.strip()


def _short(value, limit=300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " ..."


def log_decision(iteration: int, message) -> dict:
    calls = [{"tool": c["name"], "input": c["args"]} for c in (getattr(message, "tool_calls", None) or [])]
    action = "call_tool" if calls else "final_answer_or_question"
    thinking = (getattr(message, "additional_kwargs", {}) or {}).get("reasoning_content") or ""
    reasoning = " ".join(thinking.split())[:300] or (message_text(message)[:300] if calls else "")
    entry = {
        "iteration": iteration,
        "action": action,
        "reasoning": reasoning,
        "tool_calls": calls,
    }
    print(f"[iteration {iteration}] action: {action}")
    if reasoning:
        print(f"    reasoning: {reasoning[:160]}{' ...' if len(reasoning) > 160 else ''}")
    for c in calls:
        print(f"    -> {c['tool']}({_short(c['input'])})")
    return entry


def log_tool(iteration: int, call: dict, result: str) -> dict:
    try:
        output = json.loads(result)
    except (TypeError, ValueError):
        output = result
    print(f"[iteration {iteration}] <- {call['name']}: {_short(output)}")
    return {"iteration": iteration, "action": "tool_result", "tool": call["name"],
            "input": call["args"], "output": output}


def save_log(question: str, entries: list, answer: str):
    """Append one run (question, every iteration, answer) to logs/run_YYYYMMDD.jsonl."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"run_{datetime.now():%Y%m%d}.jsonl"
    record = {"time": datetime.now().isoformat(timespec="seconds"), "question": question,
              "iterations": entries, "answer": answer}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return path
