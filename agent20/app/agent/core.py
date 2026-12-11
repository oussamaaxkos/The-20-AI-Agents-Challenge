from langchain_core.messages import HumanMessage
from app.graph.workflow import build_graph
from app.security import sanitize_output, validate_user_input


class ResearchAgent:
    def __init__(self, checkpointer=None):
        self.graph = build_graph(checkpointer=checkpointer)

    def run(self, query: str, session_id: str = "default") -> str:
        """Validate input, execute the LangGraph workflow, and sanitize output."""
        validated = validate_user_input(query=query, session_id=session_id)
        config = {"configurable": {"thread_id": validated.session_id}}
        initial_state = {"messages": [HumanMessage(content=validated.query)]}
        result = self.graph.invoke(initial_state, config=config)
        return sanitize_output(result["messages"][-1].content)

    def get_history(self, session_id: str = "default") -> list[dict]:
        """Return the persisted conversation history for a session."""
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        messages = snapshot.values.get("messages", []) if snapshot.values else []
        return [
            {"role": msg.type, "content": msg.content}
            for msg in messages
            if msg.type in ("human", "ai") and msg.content
        ]