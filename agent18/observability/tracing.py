import os
import time

from observability.metrics import record


def report_langsmith_status():
    enabled = os.getenv("LANGSMITH_TRACING", "").strip().lower() in {
        "true",
        "1",
        "yes",
    }
    if not enabled:
        print("[OBSERVABILITY] LangSmith tracing is disabled.")
        return False

    required = (
        "LANGSMITH_API_KEY",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
    )
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise ValueError(
            "LangSmith tracing is enabled but these variables are missing: "
            + ", ".join(missing)
        )

    print(
        "[OBSERVABILITY] LangSmith tracing enabled for "
        f"{os.environ['LANGSMITH_AGENT_ID']} "
        f"({os.environ['LANGSMITH_AGENT_ENVIRONMENT']})."
    )
    return True


def traced(name, node):
    def wrapper(state):
        start = time.perf_counter()
        try:
            update = node(state)
        except Exception as error:
            record(name, time.perf_counter() - start, "FAILED", [], str(error))
            raise

        tools = [
            tool
            for value in update.values() if isinstance(value, dict)
            for tool in value.get("tools_used", [])
        ]
        record(name, time.perf_counter() - start, "OK", tools)
        return update

    return wrapper