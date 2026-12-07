from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.types import Command
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from typing import TypedDict
from pydantic import BaseModel, Field


load_dotenv()

class PlanTask(TypedDict):
    task:str
    completed: bool
    result: str

class AgentState(TypedDict):
    user_request: str
    plan: list[PlanTask]


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

class Plan(BaseModel):
    steps: list[str] = Field(
        description="Ordered list of atomic, sequential tasks."
    )

planner_llm = llm.with_structured_output(Plan)



def planner(state: AgentState):
    response = planner_llm.invoke(
        f""" 
        Break this request into clear, sequential tasks:
        {state['user_request']}
        Generate all necessary tasks in execution order.
        """
    )

    plan = [
        {
            "task": step,
            "completed": False,
            "result": ""
        }
        for step in response.steps
    ]
    return {"plan": plan}




def executor(state: AgentState):
    plan = state['plan']
    previous_results = []

    for task in plan:
        response = llm.invoke(f""" 
            Execute the folllowing task:
            {task['task']}
            Results from previous tsaks:
            {previous_results}
            Use previous results when relevant.
        """)
        task['result'] = response.content
        task['complted'] = True

        previous_results.append(response.content)
    return {"plan":plan}


builder = StateGraph(AgentState)

builder.add_node("planner", planner)
builder.add_node("executor", executor)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_edge("executor", END)

graph = builder.compile()

result = graph.invoke({
    "user_request": "Research LangGraph and explain its main features.",
    "plan": []
})

for step in result["plan"]:
    print(f"Task: {step['task']}")
    print(f"Completed: {step['completed']}")
    print(f"Result: {step['result']}")