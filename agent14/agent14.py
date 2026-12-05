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
from langgraph.types import Command
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage

class AgentState(TypedDict):
    user_request: str

    research_findings: str
    research_complete: bool

    technical_analysis: str
    analysis_complete: bool

    critic_feedback: str
    approved: bool

    next_agent: str

    final_report: str

# in langraph, each agent can be implemented as a node:

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

@tool
def search_tool(query: str) -> Command:
    """ Simulate a search tool that returns relevant information based on the query"""
    # In a real implementation, this would perform a search and return results
    research_findings  = f"Research findings for '{query}'"
    research_complete = True
    return Command( graph=Command.PARENT ,update = {"research_findings": research_findings, "research_complete": research_complete} )

    # if you want a tool inside a nested agent to update the parent graph, LangGraph supports Command.PARENT

@tool
def analysis_tool(data: str) -> Command:
    """ Simulate an analysis tool that processes data and returns insights"""
    # In a real implementation, this would analyze the data and return insights
    return Command(graph= Command.PARENT ,update = {"technical_analysis": f"Analysis of '{data}'", "analysis_complete": True})

@tool
def critique_tool(report: str) -> Command:
    """ Simulate a critique tool that evaluates a report and provides feedback"""
    # In a real implementation, this would evaluate the report and return feedback
    return Command( graph=Command.PARENT ,update = {"critic_feedback": f"Critique of '{report}'", "approved": False})

@tool
def writer_tool(content: str) -> Command:
    """ Simulate a writer tool that generates a final report based on content"""
    # In a real implementation, this would generate a report based on the content
    return Command(graph=Command.PARENT ,update = {"final_report": f"Final report based on '{content}'"})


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
    # Orchestrator l    ogic to manage the flow between agents
    reponse = llm_with_agents.invoke([
        SystemMessage(content="You are an orchestrator Managing the flow between research, analysis, critique, and writing."),
        HumanMessage(content=f"User Request: {state['user_request']}"),
    ])


def research_router(state: AgentState): 
    if state["research_complete"]:
        return "analyst"
    return "researcher"

def critique_router(state: AgentState):
    if state["approved"]:
        return "writer"
    return "analyst"








