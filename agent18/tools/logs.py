import json
from pathlib import Path

from langchain_core.tools import tool

DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "logs.json"
)

def load_logs():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

@tool
def get_application_logs() -> dict:
    """Retrieve application logs related to the current incident."""
    return load_logs()

@tool
def filter_logs_by_level(level: str) -> list[dict]:
    """Retrieve application logs filtered by severity level: ERROR, WARNING, or INFO."""
    data = load_logs()
    return [
        log for log in data["logs"]
        if log["level"].upper() == level.upper()
    ]