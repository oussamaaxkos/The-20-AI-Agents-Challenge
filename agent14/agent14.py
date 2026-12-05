import asyncio
import sys
from pathlib import Path
from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.types import Command
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()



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
    return Command( graph=Command.PARENT ,update = {"critic_feedback": f"Critique of '{report}'", "approved": True})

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

        TOOL-CALL RULES:
        - Keep arguments concise.
        - Avoid unnecessary special characters.
        - Properly escape JSON string values.
        - Summarize information when necessary.

        Return a detailed technical analysis.
    """
)

critiquer = create_agent(
    model=llm,
    tools=[critique_tool],
    system_prompt="""
        You are a critic.
        Evaluate the technical analysis and provide constructive feedback.

        IMPORTANT TOOL-CALL RULES:
        - Keep tool arguments concise.
        - Never include unnecessary Markdown formatting.
        - Avoid double quotes inside string values.
        - Do not generate incomplete JSON.
        - Properly escape special characters.
        - Summarize long reports before passing them to tools.

        Return feedback on the analysis.
    """
)

writer = create_agent(
    model=llm,
    tools=[],
    system_prompt="""
    You are a professional technical report writer.

    Your task is to produce a comprehensive, well-structured,
    and professional report based on the information provided.

    Instructions:
    - Combine the research findings, technical analysis, and critic feedback.
    - Organize the report with clear headings and logical sections.
    - Maintain technical accuracy and consistency.
    - Explain complex concepts clearly.
    - Avoid repetition, unnecessary details, and unsupported claims.
    - Incorporate the critic's feedback and address identified weaknesses.
    - Use Markdown formatting.
    - Return the complete report directly as text.
    - Do not call tools.
    """
)

llm_with_agents = llm.bind_tools([search_tool, analysis_tool, critique_tool, writer_tool])

def orchestrator_node(state:AgentState) -> dict:
    if not state["research_complete"]:
        next_agent = "researcher"
    elif not state["analysis_complete"]:
        next_agent = "analyst"
    elif not state["approved"]:
        next_agent = "critic"
    elif not state["final_report"]:
        next_agent = "writer"
    else:
        next_agent = "END"
    return {
        "next_agent": next_agent
    }

def rsearcher_node(state:AgentState) -> dict:
    result = rsearcher.invoke({
        "messages":[
            HumanMessage(content=state["user_request"])
        ]
    })

    return {
        "research_findings": result["messages"][-1].content,
        "research_complete":True
    }

def analyst_node(state:AgentState) -> dict:
    result = analyzer.invoke({
        "messages":[
            HumanMessage(content=state["research_findings"])
        ]
    })

    return {
        "technical_analysis": result["messages"][-1].content,
        "analysis_complete":True
    }

def critic_node(state:AgentState) -> dict:
    result = critiquer.invoke({
        "messages":[
            HumanMessage(content=state["technical_analysis"])
        ]
    })

    return {
        "critic_feedback": result["messages"][-1].content,
        "approved":False
    }

def writer_node(state:AgentState) -> dict:
    result = writer.invoke({
        "messages":[
            HumanMessage(content=f"{state['research_findings']}\n{state['technical_analysis']}\n{state['critic_feedback']}")
        ]
    })

    return {
        "final_report": result["messages"][-1].content
    }

workflow = StateGraph(AgentState)

workflow.add_node("orchestrator", orchestrator_node)
workflow.add_node("researcher", rsearcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("critic", critic_node)
workflow.add_node("writer", writer_node)

workflow.add_edge(START, "orchestrator")
workflow.add_conditional_edges("orchestrator", lambda state: state["next_agent"],{
    "researcher": "researcher",
    "analyst": "analyst",
    "critic": "critic",
    "writer": "writer",
    "END": END
})

workflow.add_edge("researcher", "orchestrator")
workflow.add_edge("analyst", "orchestrator")
workflow.add_edge("critic", "orchestrator")
workflow.add_edge("writer", "orchestrator")

app = workflow.compile()

result = app.invoke({
    "user_request": "Research the latest advancements in AI and their applications in healthcare.",

    "research_findings": "",
    "research_complete": False,

    "technical_analysis": "",
    "analysis_complete": False,

    "critic_feedback": "",
    "approved": False,

    "next_agent": "",
    "final_report": ""
})

print("Final Report:\n", result["final_report"])











