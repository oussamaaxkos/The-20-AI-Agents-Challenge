from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

from agents.log_analyzer import analyze_logs
from agents.metrics_analyzer import analyze_metrics
from agents.solution_planner import plan_solution

load_dotenv()


class IncidentState(TypedDict, total=False):
    incident: str
    log_result: dict
    metrics_result: dict
    solution: str
    report: str


def logs_node(state: IncidentState):
    return {"log_result": analyze_logs(state["incident"])}


def metrics_node(state: IncidentState):
    return {"metrics_result": analyze_metrics(state["incident"])}


def findings(state: IncidentState) -> str:
    return (
        f"INCIDENT: {state['incident']}\n\n"
        f"LOG FINDINGS:\n{state['log_result']['analysis']}\n\n"
        f"METRICS FINDINGS:\n{state['metrics_result']['analysis']}"
    )


def planner_node(state: IncidentState):
    return {"solution": plan_solution(findings(state))}


def report_node(state: IncidentState):
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    prompt = (
        "Write a short incident report with these sections: Summary, "
        "Root Cause, Evidence, Recommendations, Confidence. "
        "Use only the information below. Separate proven facts from "
        "hypotheses.\n\n"
        f"{findings(state)}\n\nPROPOSED SOLUTION:\n{state['solution']}"
    )
    return {"report": llm.invoke(prompt).content}


graph = StateGraph(IncidentState)
graph.add_node("logs", logs_node)
graph.add_node("metrics", metrics_node)
graph.add_node("planner", planner_node)
graph.add_node("final_report", report_node)

graph.add_edge(START, "logs")
graph.add_edge(START, "metrics")
graph.add_edge(["logs", "metrics"], "planner")  # waits for both
graph.add_edge("planner", "final_report")
graph.add_edge("final_report", END)

investigator = graph.compile()


if __name__ == "__main__":
    result = investigator.invoke(
        {"incident": "Customers cannot complete checkout. Investigate."}
    )
    print(result["report"])