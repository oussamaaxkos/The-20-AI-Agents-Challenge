import time

from agents.investigator import investigator
from evaluation.dataset import CASES
from evaluation.evaluators import (
    check_root_cause,
    check_evidence,
    check_tools,
    judge_grounding,
)
from observability.metrics import save_run
from observability.tracing import report_langsmith_status


def evaluate_case(case):
    start = time.perf_counter()
    result = investigator.invoke({"incident": case["incident"]})
    seconds = time.perf_counter() - start
    save_run(seconds)

    report = result["report"]
    tools = (
        result["log_result"]["tools_used"]
        + result["metrics_result"]["tools_used"]
    )
    unsupported = judge_grounding(report)

    scores = {
        "root_cause": check_root_cause(report, case),
        "evidence": check_evidence(report, case),
        "tool_selection": check_tools(tools),
        "grounded": not unsupported,
        "latency": seconds <= case["max_seconds"],
    }
    return {
        "case": case["name"],
        "report": report,
        "tools": tools,
        "unsupported_claims": unsupported,
        "scores": scores,
    }


def run_evaluation(cases=None):
    cases = CASES if cases is None else cases
    results = []
    for case in cases:
        print(f"Running case: {case['name']} ...")
        evaluated = evaluate_case(case)
        results.append(evaluated)

        print(f"\n===== EVALUATION: {evaluated['case']} =====")
        for name, passed in evaluated["scores"].items():
            print(f"{name:<15} {'PASS' if passed else 'FAIL'}")
        print(
            f"Score: {sum(evaluated['scores'].values())}/"
            f"{len(evaluated['scores'])}"
        )
        for claim in evaluated["unsupported_claims"]:
            print(" - Unsupported:", claim)
    return results


def main():
    report_langsmith_status()
    return run_evaluation()


if __name__ == "__main__":
    main()