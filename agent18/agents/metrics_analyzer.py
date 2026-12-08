from agents.base import run_tool_agent
from tools.metrics import (
    get_infrastructure_metrics,
    get_database_status,
    get_service_status,
)

PROMPT = """You are an infrastructure analyst investigating a production incident.
Use your tools to retrieve data before drawing conclusions.
Report: abnormal values, normal values, and the likely bottleneck.
A service marked healthy or running can still be failing, so compare
status with the metrics. Cite only evidence returned by tools."""


def analyze_metrics(incident: str) -> dict:
    return run_tool_agent(
        PROMPT,
        incident,
        [get_infrastructure_metrics, get_database_status, get_service_status],
    )