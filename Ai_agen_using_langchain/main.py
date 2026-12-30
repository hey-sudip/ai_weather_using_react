
import os
import certifi
import requests

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_tavily import TavilySearch

from langchain_classic.agents import (
    create_react_agent,
    AgentExecutor
)

# =====================================
# ENVIRONMENT
# =====================================

os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

if not all([GROQ_API_KEY, TAVILY_API_KEY, WEATHERSTACK_API_KEY]):
    raise ValueError("One or more API keys are missing.")

# =====================================
# WEATHER TOOL
# =====================================

@tool
def get_weather_data(city: str) -> str:
    """Fetch current weather information for a city."""

    url = "https://api.weatherstack.com/current"

    params = {
        "access_key": WEATHERSTACK_API_KEY,
        "query": city
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        if "current" not in data:
            return f"Weather API error: {data.get('error', {}).get('info', 'Unknown error')}"

        current = data["current"]

        return (
            f"City: {city}\n"
            f"Temperature: {current['temperature']}°C\n"
            f"Weather: {current['weather_descriptions'][0]}\n"
            f"Humidity: {current['humidity']}%"
        )

    except requests.RequestException as e:
        return f"Weather request failed: {str(e)}"


# =====================================
# SEARCH TOOL
# =====================================

search_tool = TavilySearch(max_results=2)

tools = [search_tool, get_weather_data]


# =====================================
# LLM
# =====================================

model = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0
)


# =====================================
# REACT AGENT
# =====================================

from langsmith import Client

client = Client()

prompt = client.pull_prompt(
    "hwchase17/react",
    dangerously_pull_public_prompt=True
)

agent = create_react_agent(
    llm=model,
    tools=tools,
    prompt=prompt
)


# =====================================
# AGENT EXECUTOR
# =====================================

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)


# =====================================
# INVOKE
# =====================================

response = agent_executor.invoke({
    "input": (
        "Find the capital of India "
        "and then find its current weather."
    )
})

print(response["output"])
