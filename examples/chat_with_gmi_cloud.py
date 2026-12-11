# Run with: GMI_API_KEY=... python examples/chat_with_gmi_cloud.py
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage

from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator

messages = [
    ChatMessage.from_system("You are a concise assistant."),
    ChatMessage.from_user("In three bullet points, why would someone run open models on GMI Cloud?"),
]

generator = GMICloudChatGenerator(streaming_callback=print_streaming_chunk)
result = generator.run(messages)
print("\n\nModel:", result["replies"][0].meta.get("model"))
print("Usage:", result["replies"][0].meta.get("usage"))
