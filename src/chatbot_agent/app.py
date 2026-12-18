from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
import math
import requests
import uuid
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os 
from typing import Any
from langgraph.types import interrupt, Command 


load_dotenv()

model = init_chat_model(
    model_provider="google_genai", 
    model ="gemini-2.5-flash",
    temperature=0.7,
    max_output_tokens=1024,
    top_p=0.95,
    top_k=40,
    timeout = 30,
    max_retries = 3,
    load_env=True
    
)

embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-001"
)

def ingest_rag_document(file_path):
    DB_PATH = "faiss_db"
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(DB_PATH)


def get_retriver():
    DB_PATH = "faiss_db"
    vector_store = FAISS.load_local(
        folder_path = DB_PATH,
        embedding = embeddings,
        allow_dangerous_deserialization=True
    )

    retriver = vector_store.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k": 3}
    )

    return retriver 

#rag_tool 
@tool 
def rag_tool(query: str) -> str:

    """Retrieves relevant information from the uploaded PDF or document using a RAG approach and returns the answer as a string."""
    retriver = get_retriver()
    documents = retriver.invoke(query)

    if not documents:
        return "No relevant information found in the uploaded document."

    formatted_documents = []

    for index , document in enumerate(documents, start = 1):
        source = document.metadata.get("source", "Unknown Source")
        page = document.metadata.get("page", "Unknown Page")
        formatted_documents.append(
            f"Document {index} \n",
            f"Source:{source}",
            f"Page {page}",
            f"Content: {document.page_content}\n")

    return "\n".join(formatted_documents)
 

@tool 
def calculator(expression : str) -> str:
    """Evaluates a mathematical expression and returns the result as a string."""

    try : 
        allowed = {
            "math" : math,
            "abs" : abs,
            "round" : round,
            "min" : min,
            "max" : max,
            "sum" : sum,
        }

        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)

    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool 
def get_stock_price(symbol : str) -> dict :

    """Fetches the current stock price for a given symbol using the Yahoo Finance API."""

    url =  f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=9MZO2JUBR7IFNTOI"
    r = requests.get(url)
    return r.json()

tools = [calculator, get_stock_price, rag_tool]
model_with_tools = model.bind_tools(tools)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]


def chat_node(state : ChatState):

    """LLM node that can answer directly or call an appropriate tool."""

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` when the user wants to purchase a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    ) 


    messages = [
        system_message,
        *state["messages"]
    ]

    decision = interrupt({
        "type" : "approval",
        "reason" : "Model is about to make a tool call",
        "question" : state["messsages"][-1].content,
        "instruction" : "Do you approve the model's tool call?"
    })

    if decision['approved'] == 'no':
        return {'messages': [AIMessage(content="Tool call rejected by user")]}

    else:
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

        
tool_node = ToolNode(tools)


@st.cache_resource
def get_chatbot():
    checkpoint = InMemorySaver()

    graph = StateGraph(ChatState)

    graph.add_node('chat_node', chat_node)
    graph.add_node('tools', tool_node)

    #add edges
    graph.add_edge(START, 'chat_node')
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge('tools', 'chat_node')

    chatbot = graph.compile(checkpointer=checkpoint)
    return chatbot, checkpoint


chatbot, checkpoint = get_chatbot()


def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)



def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)



if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

add_thread(st.session_state["thread_id"])


st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()
    st.rerun()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    is_active = thread_id == st.session_state["thread_id"]
    label = f" {thread_id[:8]}..." if is_active else f"{thread_id[:8]}..."
    if st.sidebar.button(label, key=f"thread_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                temp_messages.append({"role": "user", "content": _extract_text(msg.content)})
            elif isinstance(msg, AIMessage) and msg.content:
                temp_messages.append({"role": "assistant", "content": _extract_text(msg.content)})

        st.session_state["message_history"] = temp_messages
        st.rerun()



st.title("Agentic Chatbot")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    with st.chat_message("assistant"):
        try:
            response = chatbot.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
            ai_message = _extract_text(response["messages"][-1].content)
            st.markdown(ai_message)
            st.session_state["message_history"].append(
                {"role": "assistant", "content": ai_message}
            )
        except Exception as e:
            st.error(f"Request failed (check API key): {e}")



