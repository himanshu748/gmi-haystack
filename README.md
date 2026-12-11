# gmi-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/gmi-haystack.svg)](https://pypi.org/project/gmi-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/gmi-haystack.svg)](https://pypi.org/project/gmi-haystack)

Use models served by [GMI Cloud](https://www.gmicloud.ai/) in [Haystack](https://haystack.deepset.ai/) pipelines and agents.

`GMICloudChatGenerator` talks to GMI Cloud's OpenAI-compatible Inference Engine at `https://api.gmi-serving.com/v1`. It supports:

- chat completion with any chat model GMI Cloud serves
- streaming
- tool calling, so it works with Haystack's `Agent`
- structured output with a JSON schema or a Pydantic model
- sync and async (`run_async`)
- saving and loading pipelines as YAML

## Installation

```bash
pip install gmi-haystack
```

## Setup

Create an API key in the GMI Cloud console and export it:

```bash
export GMI_API_KEY="your-gmi-cloud-api-key"
```

`GMI_CLOUD_API_KEY` works too, if that is what your setup already uses. You can also pass a key directly with `api_key=Secret.from_token(...)`.

## Usage

### Chat

```python
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator

generator = GMICloudChatGenerator()  # deepseek-ai/deepseek-v4.1-flash-1017 by default
result = generator.run([ChatMessage.from_user("Explain retrieval-augmented generation in two sentences.")])
print(result["replies"][0].text)
```

Pick another model with `model=`, and pass sampling options with `generation_kwargs`:

```python
generator = GMICloudChatGenerator(
    model="deepseek-ai/deepseek-v4.1-flash-1017",
    generation_kwargs={"temperature": 0.2, "max_tokens": 512},
)
```

To see which models your key can use:

```bash
curl -s https://api.gmi-serving.com/v1/models -H "Authorization: Bearer $GMI_API_KEY"
```

### Streaming

```python
from haystack.components.generators.utils import print_streaming_chunk

generator = GMICloudChatGenerator(streaming_callback=print_streaming_chunk)
generator.run([ChatMessage.from_user("Write a haiku about GPUs.")])
```

### In a RAG pipeline

```python
from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator

store = InMemoryDocumentStore()
store.write_documents(
    [
        Document(content="GMI Cloud serves open models through an OpenAI-compatible API."),
        Document(content="Haystack is an open source framework for building LLM applications."),
    ]
)

template = [
    ChatMessage.from_user(
        "Answer using only these documents:\n"
        "{% for doc in documents %}- {{ doc.content }}\n{% endfor %}\n"
        "Question: {{ question }}"
    )
]

pipe = Pipeline()
pipe.add_component("retriever", InMemoryBM25Retriever(document_store=store))
pipe.add_component("prompt", ChatPromptBuilder(template=template, required_variables=["question", "documents"]))
pipe.add_component("llm", GMICloudChatGenerator())
pipe.connect("retriever.documents", "prompt.documents")
pipe.connect("prompt.prompt", "llm.messages")

question = "What API does GMI Cloud expose?"
result = pipe.run({"retriever": {"query": question}, "prompt": {"question": question}})
print(result["llm"]["replies"][0].text)
```

### Tool calling and agents

```python
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import tool
from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It's sunny and 24°C in {city}."


agent = Agent(chat_generator=GMICloudChatGenerator(), tools=[get_weather])
result = agent.run([ChatMessage.from_user("What's the weather in Lucknow?")])
print(result["messages"][-1].text)
```

More runnable scripts are in [`examples/`](examples).

## Development

```bash
pip install hatch
hatch run test:unit          # unit tests, no API key needed
hatch run test:integration   # live tests, needs GMI_API_KEY
hatch run fmt-check          # lint and format check
hatch run test:types         # mypy
```

## License

Apache-2.0. `gmi-haystack` is a community integration and is not made by GMI Cloud or deepset.
