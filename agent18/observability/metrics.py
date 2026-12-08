import json
from datetime import datetime
from pathlib import Path

RUNS_FILE = Path(__file__).resolve().parent / "runs.jsonl"
events = []


def record(agent, seconds, status, tools, error=None):
    events.append({
        "agent": agent,
        "seconds": round(seconds, 2),
        "status": status,
        "tools": tools,
        "error": error,
    })


def save_run(total_seconds):
    run = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_seconds": round(total_seconds, 2),
        "events": list(events),
    }
    with open(RUNS_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(run) + "\n")

    print("\n===== EXECUTION METRICS =====")
    for e in events:
        print(f"{e['agent']:<14} {e['seconds']:>6}s  {e['status']}  {e['tools']}")
        if e["error"]:
            print("   Error:", e["error"])
    print(f"Total: {run['total_seconds']}s")
    events.clear()


def load_runs():
    """Load saved runs from the JSON Lines metrics file."""
    if not RUNS_FILE.exists():
        return []

    runs = []
    with open(RUNS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs