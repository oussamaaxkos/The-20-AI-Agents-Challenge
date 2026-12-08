import re
import unicodedata

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from tools.logs import load_logs
from tools.metrics import load_infrastructure

load_dotenv()


class Verdict(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Statements presented as fact that the data does not support"
    )


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\u2010-\u2015-]", " ", text)
    text = re.sub(r"\s*percent\b", "%", text)
    return re.sub(r"\s*/\s*", "/", text)


def check_root_cause(report, case):
    return bool(re.search(case["root_cause_pattern"], normalize(report)))


def check_evidence(report, case):
    text = normalize(report)
    return all(re.search(p, text) for p in case["evidence_patterns"])


def check_tools(tools):
    used_logs = {"get_application_logs", "filter_logs_by_level"} & set(tools)
    return bool(used_logs) and "get_infrastructure_metrics" in tools


def judge_grounding(report):
    judge = ChatGroq(
        model="openai/gpt-oss-120b", temperature=0
    ).with_structured_output(
        Verdict,
        method="json_schema",
        strict=True,
    )

    data = (
        f"LOGS AND INCIDENT: {load_logs()}\n"
        f"INFRASTRUCTURE: {load_infrastructure()}\n"
        "ACTION HISTORY: No remediation has been executed. "
        "The incident is still unresolved."
    )

    verdict = judge.invoke(
        "You are a fact checker. List claims in the REPORT that contradict "
        "the DATA or add facts that are not in it.\n"
        "Do not list proposed actions, labelled hypotheses, or reasonable "
        "conclusions from the logs and metrics.\n"
        "If every claim is acceptable, return an empty list.\n\n"
        f"DATA:\n{data}\n\nREPORT:\n{report}"
    )
    return verdict.unsupported_claims