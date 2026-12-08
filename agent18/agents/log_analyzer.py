from agents.base import run_tool_agent
from tools.logs import get_application_logs, filter_logs_by_level

PROMPT = """You are a log analyst investigating a production incident.
Use your tools to retrieve the logs before drawing conclusions.
Report: key errors, their order in time, and the likely cause.
Cite only evidence returned by tools. Say if evidence is insufficient."""


def analyze_logs(incident: str) -> dict:
    return run_tool_agent(
        PROMPT, incident, [get_application_logs, filter_logs_by_level]
    )