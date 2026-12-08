import os
from pathlib import Path

from dotenv import load_dotenv

from agent import agent


load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def main() -> None:
    print("=== Agent 18: Agent Evaluation & Observability ===")

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY not found in agent18/.env")

    while True:
        incident = input("\nIncident (or 'exit'): ").strip()
        if incident.lower() in {"exit", "quit"}:
            break
        if not incident:
            continue

        result = agent.invoke({"incident": incident})
        print("\n===== INCIDENT REPORT =====")
        print(result["report"])


if __name__ == "__main__":
    main()