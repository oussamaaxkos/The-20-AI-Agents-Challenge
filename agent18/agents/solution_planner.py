from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()

PROMPT = """ You are a DevOps solution planner.
Based only on the findings provided, propose:
1. Immediate actions to restore service
2. Permanent fixes
3. How to verify the fix worked
Flag risky actions that need human approval. Do not invent evidence.
"""


def plan_solution(findings: str) -> str:
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    response = llm.invoke(
        [SystemMessage(content=PROMPT), HumanMessage(content=findings)]
    )
    return response.content