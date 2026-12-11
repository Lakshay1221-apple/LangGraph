from chatbot_backend import chatbot 
import streamlit as st 
from langchain_core.messages import BaseMessage , HumanMessage 

st.title("LangGraph Chatbot")

thread_id = "1"

config = {'configurable' : {'thread_id' : thread_id}}

user_input = st.chat_input("type here")

if user_input:
    with st.chat_message('user'):
        st.text(user_input)

response = chatbot.invoke({'messages' : [HumanMessage(content = "What is OOP?")]})

print(response['messages'][-1].content)