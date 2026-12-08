import time

from observability.metrics import record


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