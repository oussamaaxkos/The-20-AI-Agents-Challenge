from pathlib import Path
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# 1. Document Ingestion & Vector Store Setup
def build_or_load_vectorstore() -> Chroma:
    DOCS_DIR.mkdir(exist_ok=True)

    # Create a sample file if docs/ is empty so the script works immediately
    sample_file = DOCS_DIR / "architecture_notes.md"
    if not any(DOCS_DIR.iterdir()):
        sample_file.write_text(
            "# Project TIZRI & Valcyon Notes\n"
            "- Valcyon is a local Python RAG framework using MinerU parsing, GLiNER entity extraction, and KeyBERT.\n"
            "- Hybrid retrieval combines dense vector search (Qdrant) with sparse keyword matching (BM25).\n"
            "- Chunk size best practice for technical docs is 500 to 800 characters with 100-character overlap.\n",
            encoding="utf-8",
        )

    # Load existing vector DB if already indexed
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)

    # Load .md/.txt and .pdf files
    md_loader = DirectoryLoader(str(DOCS_DIR), glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    txt_loader = DirectoryLoader(str(DOCS_DIR), glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    pdf_loader = DirectoryLoader(str(DOCS_DIR), glob="**/*.pdf", loader_cls=PyPDFLoader)

    raw_docs = md_loader.load() + txt_loader.load() + pdf_loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(raw_docs)

    print(f"Indexed {len(chunks)} chunks from {len(raw_docs)} document(s) into Chroma.")
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


vectorstore = build_or_load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# 2. RAG Retrieval Tool
@tool
def search_docs(query: str) -> str:
    """Search the local knowledge base documents for relevant context to answer the user's question."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant documents found."

    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        source = Path(doc.metadata.get("source", "unknown")).name
        formatted_chunks.append(f"[{i}] (Source: {source})\n{doc.page_content}")
    return "\n\n--\n\n".join(formatted_chunks)


tools = [search_docs]
llm_with_tools = llm.bind_tools(tools)


# 3. Agent State & Graph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def chat_node(state: AgentState) -> dict:
    system_prompt = SystemMessage(
        content=(
            "You are a grounded RAG assistant.\n"
            "- Always call `search_docs` when the user asks about technical notes, project details, or document content.\n"
            "- Base your answers strictly on retrieved chunks and cite the source filename.\n"
            "- If the retrieved context does not contain the answer, say you don't have that information in your documents."
        )
    )
    response = llm_with_tools.invoke([system_prompt, *state["messages"][-10:]])
    return {"messages": [response]}


builder = StateGraph(AgentState)
builder.add_node("chat", chat_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chat")
builder.add_conditional_edges("chat", tools_condition)
builder.add_edge("tools", "chat")

app = builder.compile()


# 4. CLI Runner
if __name__ == "__main__":
    messages: list[AnyMessage] = []
    print("RAG Agent ready. Ask about your documents in ./docs (type 'exit' to quit).")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        messages.append(HumanMessage(content=user_input))
        result = app.invoke({"messages": messages})
        messages = result["messages"]

        print("AI:", messages[-1].content)