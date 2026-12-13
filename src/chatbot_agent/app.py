from chatbot_backend import chatbot 
import streamlit as st 
from langchain_core.messages import BaseMessage , HumanMessage 
import uuid 

st.title("LangGraph Chatbot")

def generate_thread_id():
    return str(uuid.uuid4())

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state["chat_threads"].append(thread_id);

CONFIG  = {'configurable' : {'thread_id' : generate_thread_id()}}

if "message_history" not in st.session_state:
    st.session_state['message_history'] = []    

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input("type here")

if user_input:
    st.session_state['message_history'].append({"role" : "user", "content" : user_input})
    with st.chat_message('user'):
        st.text(user_input)

with st.chat_message("assistant"):
    st.write("Thinking...")

    ai_message = st.write_stream(
        message_chunk.content for message_chunk, metadata in chatbot.stream(
            {'messages' : [HumanMessage(content=user_input)]},
            config = CONFIG,
            stream_mode = "messages"
        )
    )

    st.session_state['message_history'].append({"role" : "assistant", "content" : ai_message})


