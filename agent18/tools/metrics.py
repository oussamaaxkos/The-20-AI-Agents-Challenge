import json
from pathlib import Path

from langchain_core.tools import tool

DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "infrastructure.json"
)


def load_infrastructure():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@tool
def get_infrastructure_metrics() -> dict:
    """Retrieve CPU, memory, API error rate, and database connection metrics."""
    return load_infrastructure()["metrics"]


@tool
def get_database_status() -> dict:
    """Retrieve database status and connection information."""
    return load_infrastructure()["database"]


@tool
def get_service_status() -> dict:
    """Retrieve service status and health information."""
    return load_infrastructure()["services"]