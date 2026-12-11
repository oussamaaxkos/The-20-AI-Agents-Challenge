import ast
import operator
from datetime import datetime, timezone
from langchain_core.tools import tool
from app.rag.vector_store import retrieve_documents


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg
}

def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported mathematical expression")

@tool
def get_current_utc_time() -> str:
    """Return the current date and time in UTC (ISO-8601 format)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

@tool
def calculate_expression(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g. '(125 * 4) / 2')."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"

@tool
def search_documents(query: str) -> str:
    """Search the uploaded research knowledge base for relevant facts and excerpts."""
    docs = retrieve_documents(query, k=3)
    if not docs:
        return "No relevant documents found in the knowledge base."

    formatted = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[{i}] (Source: {source})\n{doc.page_content}")
    return "\n\n".join(formatted)

def get_tools() -> list:
    """Return all registered tools available to the research agent."""
    return [get_current_utc_time, calculate_expression]

