from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("EngineeringOpsServer")
WORKSPACE_ROOT = Path(__file__).resolve().parent


@mcp.tool()
def list_workspace_files(extension: str = "") -> list[str]:
    """List files in the current project workspace, optionally filtered by extension (e.g., '.py')."""
    files = []
    for path in WORKSPACE_ROOT.rglob("*"):
        if path.is_file() and ".venv" not in path.parts and "__pycache__" not in path.parts:
            if not extension or path.suffix == extension:
                files.append(str(path.relative_to(WORKSPACE_ROOT)))
    return sorted(files)


@mcp.tool()
def read_workspace_file(relative_path: str) -> str:
    """Safely read a text or Python file inside the project workspace."""
    target = (WORKSPACE_ROOT / relative_path).resolve()
    if not str(target).startswith(str(WORKSPACE_ROOT)) or not target.is_file():
        return f"Access denied or file not found: {relative_path}"
    content = target.read_text(encoding="utf-8", errors="replace")
    return content[:4000] + ("\n...[truncated]" if len(content) > 4000 else "")


@mcp.tool()
def get_service_diagnostics(service_name: str) -> dict:
    """Return simulated microservice health metrics and recent error status."""
    services = {
        "auth-api": {"status": "healthy", "latency_ms": 42, "error_rate": "0.02%"},
        "rag-worker": {"status": "degraded", "latency_ms": 1840, "error_rate": "4.8%", "last_error": "Groq TPM rate limit exceeded"},
        "vector-db": {"status": "healthy", "latency_ms": 18, "error_rate": "0.00%"},
    }
    return services.get(service_name.lower(), {"status": "unknown", "available_services": list(services.keys())})


if __name__ == "__main__":
    mcp.run(transport="stdio")