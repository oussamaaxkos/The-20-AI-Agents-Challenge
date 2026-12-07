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
from langgraph.config import get_stream_writer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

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
    plan = state["plan"]
    previous_results = []
    writer = get_stream_writer()

    total = len(plan)

    for index, task in enumerate(plan, start=1):

        writer({
            "type": "task_started",
            "index": index,
            "total": total,
            "task": task["task"]
        })

        prompt = f"""
        Execute this task:
        {task['task']}

        Previous results:
        {previous_results[-2:]}

        Keep your response concise.
        """

        result = ""

        for chunk in llm.stream(prompt):
            token = chunk.content
            if isinstance(token, str):
                result += token
                writer({"type": "token", "content": token})

        task["result"] = result
        task["completed"] = True

        previous_results.append({
            "task": task["task"],
            "result": result[:1500]
        })

        writer({
            "type": "task_completed",
            "index": index,
            "total": total
        })

    return {"plan": plan}


builder = StateGraph(AgentState)

builder.add_node("planner", planner)
builder.add_node("executor", executor)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_edge("executor", END)

graph = builder.compile()

console = Console()

with Progress(
    SpinnerColumn(),
    TextColumn("[bold blue]{task.description}"),
    BarColumn(),
    TextColumn("{task.completed}/{task.total}"),
    TimeElapsedColumn(),
    console=console
) as progress:

    progress_id = progress.add_task("Planning...", total=None)

    for mode, data in graph.stream(
        {
            "user_request": "Research LangGraph and explain its main features.",
            "plan": []
        },
        stream_mode=["updates", "custom"]
    ):

        if mode == "updates":

            if "planner" in data:
                plan = data["planner"]["plan"]

                console.print("\n[bold cyan]Execution Plan:[/bold cyan]")

                for i, task in enumerate(plan, 1):
                    console.print(f"  {i}. {task['task']}")

                progress.update(
                    progress_id,
                    description="Executing tasks",
                    total=len(plan)
                )

        elif mode == "custom":

            if data["type"] == "task_started":
                console.print(
                    f"\n[bold yellow]Task {data['index']}/{data['total']}:[/bold yellow] "
                    f"{data['task']}"
                )

            elif data["type"] == "token":
                console.print(
                    data["content"],
                    end="",
                    highlight=False
                )

            elif data["type"] == "task_completed":
                progress.advance(progress_id)
                console.print("\n[bold green]✓ Task completed[/bold green]")

console.print("\n[bold green]All tasks completed![/bold green]")