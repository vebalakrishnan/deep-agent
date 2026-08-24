import os
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"]=os.getenv("OPENAI_API_KEY")
os.environ["TAVILY_API_KEY"]=os.getenv("TAVILY_API_KEY")

from tavily import TavilyClient
from typing import Literal

tavily_client=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def web_search(query:str,max_results:int=5,topic: Literal["general","sports","news","finance"]="general",
include_raw_content:bool=False):
    """Run a web search"""
    return tavily_client.search(query,
    max_results=max_results,include_raw_content=include_raw_content,topic=topic)

from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-5",   
    temperature=0,
    max_tokens=256
)

from langchain.agents import create_agent

simple_agent=create_agent(
    model=model,
    tools=[web_search]
)
# simple_agent

from deepagents import create_deep_agent

deepagent=create_deep_agent(
    model=model,
    tools=[web_search],
    system_prompt="Act as a researcher"
)
# deepagent

msgs = [{"role": "user", "content": "What is deepagent?"}]
result = deepagent.invoke({"messages": msgs})

print(result)