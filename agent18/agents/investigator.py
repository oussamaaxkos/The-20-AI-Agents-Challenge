from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

from agents.log_analyzer import analyze_logs
from agents.metrics_analyzer import analyze_metrics
from agents.solution_planner import plan_solution

import time

from observability.metrics import save_run
from observability.tracing import traced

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
        "Root Cause, Evidence, Recommendations, Confidence.\n"
        "Rules:\n"
        "- The incident is ONGOING. No action has been taken yet.\n"
        "- Recommendations are proposals only.\n"
        "- Do not say spiked, normal or baseline: there is no history "
        "or threshold data.\n"
        "- Label anything not shown in the findings as a hypothesis.\n"
        "- Give confidence as Low, Medium or High, without percentages.\n\n"
        f"{findings(state)}\n\nPROPOSED SOLUTION:\n{state['solution']}"
        "\n- Say 'first logged at', never 'began at'.\n"
    )
    return {"report": llm.invoke(prompt).content}


graph = StateGraph(IncidentState)
graph.add_node("logs", traced("logs", logs_node))
graph.add_node("metrics", traced("metrics", metrics_node))
graph.add_node("planner", traced("planner", planner_node))
graph.add_node("final_report", traced("final_report", report_node))

graph.add_edge(START, "logs")
graph.add_edge(START, "metrics")
graph.add_edge(["logs", "metrics"], "planner")  # waits for both
graph.add_edge("planner", "final_report")
graph.add_edge("final_report", END)

investigator = graph.compile()


if __name__ == "__main__":
    start = time.perf_counter()
    try:
        result = investigator.invoke(
            {"incident": "Customers cannot complete checkout. Investigate."}
        )
        print(result["report"])
    finally:
        save_run(time.perf_counter() - start)