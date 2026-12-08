import json
from pathlib import Path

from langchain_core.tools import tool

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "infrastructure.json"
)

def load_infrastructure():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

@tool
def get_infrastructure_metrics() -> dict:
    """ Retrieve CPU, memory, API errors rate, and database connection metrics."""
    data = load_infrastructure()
    return data["metrics"]

@tool
def get_database_status() -> dict:
    """Retrieve database status and connection information."""
    data = load_infrastructure()
    return data["database"]

@tool
def get_service_status() -> dict:
    """Retrieve service status and health information."""
    data = load_infrastructure()
    return data["services"]

