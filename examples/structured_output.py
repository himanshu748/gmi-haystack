# Run with: GMI_API_KEY=... python examples/structured_output.py
# Structured output needs a model that supports response_format on GMI Cloud.
from haystack.dataclasses import ChatMessage
from pydantic import BaseModel

from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator


class Release(BaseModel):
    project: str
    version: str
    highlights: list[str]


generator = GMICloudChatGenerator(generation_kwargs={"response_format": Release})
text = "Haystack 3.6 is out with faster agents, better tracing and a new YAML loader."
result = generator.run([ChatMessage.from_user(f"Extract the release details: {text}")])
print(Release.model_validate_json(result["replies"][0].text))
