# Run with: GMI_API_KEY=... python examples/agent_with_tools.py
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import tool

from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's sunny and 24°C in {city}."


@tool
def get_population(city: str) -> str:
    """Get the population of a city."""
    return f"{city} has about 3.9 million people."


agent = Agent(
    chat_generator=GMICloudChatGenerator(),
    tools=[get_weather, get_population],
    system_prompt="Use the tools to answer. Keep answers short.",
)
result = agent.run([ChatMessage.from_user("What's the weather and population of Lucknow?")])
print(result["messages"][-1].text)
