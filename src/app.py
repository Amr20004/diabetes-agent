from src.agent.graph import ask, build_agent
from src.agent.logger import save_log
from src.config import OLLAMA_MODEL

BANNER = """Diabetes Risk Assessment Assistant (educational only, not medical advice)
Examples:
  Glucose 150, BMI 33, age 50. Am I at risk, and which test should I take?
  What are the symptoms of type 2 diabetes?
  How can I prevent type 2 diabetes?
Type 'quit' to exit, 'reset' to start a new conversation."""


def main():
    print(BANNER)
    print(f"[local LLM: {OLLAMA_MODEL} via Ollama - fully offline]")
    app = build_agent()
    history = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            break
        if question.lower() == "reset":
            history = []
            print("Conversation cleared.")
            continue
        try:
            answer, history, log = ask(app, history, question)
        except Exception as e:      # e.g. network or API-key problems with the LLM
            print(f"\n[error] The LLM call failed: {e}")
            continue
        print(f"\nAssistant: {answer}")
        path = save_log(question, log, answer)
        print(f"(log saved to {path.name})")


if __name__ == "__main__":
    main()
