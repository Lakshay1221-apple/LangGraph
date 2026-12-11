from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel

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


class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

checkpointer = InMemorySaver()

def chat_node(state : ChatState) -> ChatState:

    messages = state['messages']

    response = model.invoke(messages)

    return {"messages" : [response]}


graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")

chatbot = graph.compile(checkpointer = checkpointer)

thread = "1"


while True:

    user_message = input("Type Message: ")

    print(f"User; {user_message}")

    if user_message.lower() in ["exit", "quit", "bye"]:
        break

    config = {'cofigurable' : {'thread_id' : thread}}

    response = chatbot.invoke({"messages" : [HumanMessage(content=user_message)]}, config=config)
