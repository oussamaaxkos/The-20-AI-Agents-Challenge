import asyncio
import sys
from pathlib import Path
from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langchain_core.tools import tool


class AgentState(TypedDict):
    user_request: str

    research_findings: str
    technical_analysis: str

    critic_feedback: str
    approved: bool

    final_report: str

# in langraph, each agent can be implemented as a node:

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


@tool
def search_tool(query: str) -> str:
    """
    Search for information relevant to the user's request.

    Usage conditions:
    - Use this tool during the research phase.
    - Gather sufficient information before requesting analysis.
    - If the information is incomplete, perform additional searches.
    - Do not proceed to analysis until enough relevant information
      has been collected.

    Returns:
        Search results relevant to the query.
    """
    return f"Search results for '{query}'"


@tool
def analysis_tool(data: str) -> str:
    """
    Analyze research findings and extract technical insights.

    Usage conditions:
    - Use this tool ONLY after sufficient research data has been collected.
    - Do not analyze empty, incomplete, or irrelevant research.
    - Identify key findings, technical details, limitations,
      and potential contradictions.

    Returns:
        Structured technical analysis.
    """
    return f"Analysis of '{data}'"


@tool
def critique_tool(report: str) -> str:
    """
    Evaluate the technical analysis and determine whether it
    is sufficiently accurate and complete.

    Usage conditions:
    - Use this tool ONLY after the analysis phase is complete.
    - Identify missing information, incorrect claims,
      inconsistencies, and weaknesses.
    - Explicitly provide an approval decision: APPROVED or REJECTED.
    - If rejected, explain what needs to be improved.
    - The writer must not be called unless the result is APPROVED.

    Returns:
        Critique feedback and an approval decision.
    """
    return f"Critique of '{report}'"


@tool
def writer_tool(content: str) -> str:
    """
    Generate the final report from approved research and analysis.

    Usage conditions:
    - Use this tool ONLY after the critique phase.
    - The critic MUST have explicitly approved the analysis.
    - Never generate the final report if the critic rejected it.
    - Never assume approval when the approval status is missing.
    - Use only validated research and analysis.

    Returns:
        The final technical report.
    """
    return f"Final Report: '{content}'"


rsearcher = create_agent(
    model=llm,
    tools=[search_tool],
    system_prompt="""
        You are a research specialist.
        Find reliable information about the requested technologies.
        Return findings with sources.     
    """
)

analyzer = create_agent(
    model=llm,
    tools=[analysis_tool],
    system_prompt="""
        You are a technical analyst.
        Analyze the research findings and provide insights.
        Return a detailed technical analysis.
    """
)

critiquer = create_agent(
    model=llm,
    tools=[critique_tool],
    system_prompt="""
        You are a critic.
        Evaluate the technical analysis and provide constructive feedback.
        Return feedback on the analysis.
    """
)

writer = create_agent(
    model=llm,
    tools=[writer_tool],
    system_prompt="""
        You are a report writer.
        Compile the research findings, technical analysis, and critic feedback into a final report.
        Return the final report.
    """
)

llm_with_agents = llm.bind_tools([search_tool, analysis_tool, critique_tool, writer_tool])

def orchestrator_node(state:AgentState) -> dict:
    # Orchestrator logic to manage the flow between agents
    reponse = llm_with_agents.invoke([
        SystemMessage(content="You are an orchestrator Managing the flow between research, analysis, critique, and writing."),
        HumanMessage(content=f"User Request: {state['user_request']}"),
    ])









