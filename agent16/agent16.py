
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


class AgentState(TypedDict):
    request: str
    messages: Annotated[list[AnyMessage], add_messages]
    feedback: str


def DraftEmail(state: AgentState) -> dict:

    system = SystemMessage(
        content=(
            "You are a professional email drafting assistant. "
            "Draft an email based on the user's request. "
            "If feedback is provided, revise the previous draft "
            "according to that feedback."
            "the email should be clear, concise, and professional, no emojies. "
        )
    )

    previous_draft = (
        state["messages"][-1].content
        if state["messages"]
        else "No previous draft."
    )

    prompt = f"""
    Original request:
    {state['request']}

    Previous email draft:
    {previous_draft}

    User feedback:
    {state.get('feedback', 'No feedback yet.')}

    Instructions:
     - Revise the previous draft based on the feedback.
     - Preserve the original purpose and important information.
     - Do not ignore any user feedback
     - Return the complete updated email.
    """

    email_draft = llm.invoke([
        system,
        HumanMessage(content=prompt)
    ])

    print("\n--- UPDATED EMAIL ---")
    print(email_draft.content)

    return {
        "messages": [email_draft]
    }


def human_approval(state: AgentState) -> dict:

    feedback = interrupt({
        "draft": state["messages"][-1].content,
        "instruction": "Approve or provide feedback to revise the email."
    })

    return {
        "feedback": feedback
    }


def continue_or_end(state: AgentState):

    if state["feedback"].strip().lower() == "approve":
        print("\nEmail approved!")
        return "approved"

    print("\nFeedback received. Generating a new draft...")
    return "revise"


# BUILD GRAPH

graph = StateGraph(AgentState)

graph.add_node("DraftEmail", DraftEmail)
graph.add_node("human_approval", human_approval)

graph.add_edge(START, "DraftEmail")
graph.add_edge("DraftEmail", "human_approval")

graph.add_conditional_edges(
    "human_approval",
    continue_or_end,
    {
        "approved": END,
        "revise": "DraftEmail"
    }
)

app = graph.compile(
    checkpointer=InMemorySaver()
)


# INITIAL INVOCATION

config = {
    "configurable": {
        "thread_id": "email-1"
    }
}


result = app.invoke(
    {
        "request": "Draft an email to the team about the upcoming project deadline.",
        "messages": [],
        "feedback": ""
    },
    config=config
)


while True:
    feedback = input("\n Your feedback (Type 'approve' to finish)")
    result = app.invoke(
        Command(resume=feedback),
        config=config
    )

    if result.get("feedback","").strip().lower() == "approve":
        print("\nEmail approved! Exiting workflow.")
        break



print("\nWorkflow interrupted. Waiting for human feedback.")
