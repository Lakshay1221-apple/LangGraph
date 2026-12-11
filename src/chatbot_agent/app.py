from chatbot_backend import chatbot 
from langchain_core.messages import BaseMessage , HumanMessage 

response = chatbot.invoke({'messages' : [HumanMessage(content = "What is OOP?")]})

print(response['messages'][-1].content)