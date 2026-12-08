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


def main():
    for case in CASES:
        print(f"Running case: {case['name']} ...")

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

        print(f"\n===== EVALUATION: {case['name']} =====")
        for name, passed in scores.items():
            print(f"{name:<15} {'PASS' if passed else 'FAIL'}")
        print(f"Score: {sum(scores.values())}/{len(scores)}")
        for claim in unsupported:
            print(" - Unsupported:", claim)


if __name__ == "__main__":
    main()