from langchain_core.messages import HumanMessage
from app.graph.workflow import build_graph


class ResearchAgent:
    def __init__(self):
        self.graph = build_graph()

    def run(self, query: str) -> str:
        """Execute the LangGraph workflow for a user query."""
        initial_state = {"messages": [HumanMessage(content=query)]}
        result = self.graph.invoke(initial_state)
        return result["messages"][-1].content