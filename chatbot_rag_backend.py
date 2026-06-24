import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import requests
import tempfile
from typing import Any, Optional
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chatbot.db"

# ******************************* Setting up the rag pipeline *************************************

# Global storage for pre-thread retriever
_THREAD_RETRIEVERS:dict[str,Any]={}
_THREAD_METADATA:dict[str,dict]={}
def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build a FAISS retriever for the uploaded PDF and store it for the thread.
    """
    # streamlit returns the file bytes, we need to save it in a temporary file
    temp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name
    try:
        # Load and split
        loader=PyPDFLoader(file_path=temp_path)
        docs=loader.load()

        splitter=RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks=splitter.split_documents(docs)

        # Create vector store
        vs=FAISS.from_documents(chunks,embeddings)
        retriever=vs.as_retriever(search_type="similarity",search_kwargs={"k":4})

        # store for this thread
        _THREAD_RETRIEVERS[str(thread_id)]=retriever

        _THREAD_METADATA[str(thread_id)]={
            'filename':filename,
            'documents':len(docs),
            'chunks':len(chunks)

        }
        return {
            'filename': filename,
            'documents': len(docs),
            'chunks': len(chunks),
        }
    finally:
        os.remove(temp_path)

def _get_retriever(thread_id:Optional[str]):
    """Fetch the retriever for a thread if available."""
    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]
    return None
# ******************************** Defining Tools ***************************************

# rag tool
@tool
def rag_tool(query:str,thread_id:Optional[str]=None)->dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat-thread.
    Always include the thread_id when calling this tool

    """
    retriever=_get_retriever(thread_id)
    if retriever is None:
        return {
            'error':"No document indexed for this thread, please upload a pdf.",
            'query':query
        }
    result=retriever.invoke(query)
    context="\n\n".join(doc.page_content for doc in result)
    metadata=[doc.metadata for doc in result]
    return {
        "query":query,
        "context":context,
        "metadata":metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }

search_tool = DuckDuckGoSearchRun(region="us-en")
@tool
def calculator(first_num:float,second_num:float,operation:str):
    """
    perform a basic arithmetic operation between two numbers.
    Supported operations:add,subtract,multiply,divide.
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


@ tool
def get_stock_price(symbol:str):
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using the Alpha Vantage API key from .env.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {"error": "Missing ALPHA_VANTAGE_API_KEY in .env"}

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()

tools=[search_tool,calculator,get_stock_price,rag_tool]

model = ChatOpenAI(model= "gpt-4.1-nano")

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
llm_with_tools=model.bind_tools(tools)

from typing import TypedDict, Annotated, Any
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
def chat_node(state: ChatState,config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For questions about the uploaded PDF, call "
            "the `rag_tool` and include the thread_id "
            f"`{thread_id}`. You can also use the web search, stock price, and "
            "calculator tools when helpful. If no document is available, ask the user "
            "to upload a PDF."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}

from langgraph.graph import START,StateGraph
from langgraph.prebuilt import ToolNode,tools_condition


tool_node=ToolNode(tools)
conn=sqlite3.connect(DB_PATH,check_same_thread=False)
checkpointer=SqliteSaver(conn)
graph=StateGraph(ChatState)
graph.add_node('chat_node',chat_node)
graph.add_node('tools',tool_node)
graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')

chatbot=graph.compile(checkpointer=checkpointer)


def get_all_threads():
    all_threads=set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})
