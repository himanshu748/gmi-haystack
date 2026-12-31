# SPDX-FileCopyrightText: 2026-present Himanshu Kumar
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, ClassVar

from haystack import component, default_to_dict, logging
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import StreamingCallbackT
from haystack.tools import ToolsType, serialize_tools_or_toolset
from haystack.utils import serialize_callable
from haystack.utils.auth import Secret
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

logger = logging.getLogger(__name__)

GMI_CLOUD_API_BASE_URL = "https://api.gmi-serving.com/v1"
GMI_CLOUD_DEFAULT_MODEL = "deepseek-ai/deepseek-v4.1-flash-1017"


@component
class GMICloudChatGenerator(OpenAIChatGenerator):
    """
    Enables text generation using models served by GMI Cloud's Inference Engine.

    GMI Cloud exposes an OpenAI-compatible chat completion API, so this component builds on Haystack's
    `OpenAIChatGenerator` and points it at GMI Cloud. For the models you can use, see the
    [GMI Cloud model library](https://www.gmicloud.ai/) or call the `/v1/models` endpoint.

    You can pass any parameter that the GMI Cloud chat completion API accepts with `generation_kwargs`, either
    in `__init__` or in the `run` method.

    Key features:
    - **Chat completion** with any chat model served by GMI Cloud.
    - **Streaming** through `streaming_callback`.
    - **Tool calling** for models that support it.
    - **Structured output** with `response_format`, for models that support it.

    The API key is read from the `GMI_API_KEY` environment variable, or from `GMI_CLOUD_API_KEY` if
    `GMI_API_KEY` is not set.

    Usage example:
    ```python
    from haystack.dataclasses import ChatMessage
    from haystack_integrations.components.generators.gmicloud import GMICloudChatGenerator

    client = GMICloudChatGenerator()
    response = client.run([ChatMessage.from_user("What's Natural Language Processing? Answer in one sentence.")])
    print(response["replies"][0].text)
    ```
    """

    SUPPORTED_MODELS: ClassVar[list[str]] = [GMI_CLOUD_DEFAULT_MODEL]
    """Non-exhaustive model hints. Other GMI Cloud model IDs can be passed via `model`."""

    def __init__(
        self,
        *,
        api_key: Secret = Secret.from_env_var(["GMI_API_KEY", "GMI_CLOUD_API_KEY"]),
        model: str = GMI_CLOUD_DEFAULT_MODEL,
        streaming_callback: StreamingCallbackT | None = None,
        api_base_url: str | None = GMI_CLOUD_API_BASE_URL,
        generation_kwargs: dict[str, Any] | None = None,
        tools: ToolsType | None = None,
        tools_strict: bool = False,
        timeout: float | None = None,
        max_retries: int | None = None,
        http_client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Creates an instance of GMICloudChatGenerator.

        :param api_key:
            The GMI Cloud API key. By default it is read from the `GMI_API_KEY` environment variable, then from
            `GMI_CLOUD_API_KEY`.
        :param model:
            The ID of the GMI Cloud chat model to use, for example `deepseek-ai/deepseek-v4.1-flash-1017`.
        :param streaming_callback:
            A callback function that is called when a new token is received from the stream.
            The callback function accepts StreamingChunk as an argument.
        :param api_base_url:
            The API base URL. Omitting it or passing `None` uses `https://api.gmi-serving.com/v1`.
        :param generation_kwargs:
            Other parameters to use for the model. These parameters are sent directly to the GMI Cloud endpoint.
            Some of the supported parameters:
            - `max_tokens`: The maximum number of tokens the output text can have.
            - `temperature`: What sampling temperature to use. Higher values mean the model will take more risks.
            - `top_p`: Nucleus sampling. 0.1 means only the tokens comprising the top 10% probability mass are
                considered.
            - `stop`: Sequences where the model stops generating.
            - `response_format`: A JSON schema or a Pydantic model that enforces the structure of the model's
                response, for models that support structured output. For structured output with streaming,
                `response_format` must be a JSON schema and not a Pydantic model.
        :param tools:
            A list of Tool and/or Toolset objects, or a single Toolset, for which the model can prepare calls.
            Each tool should have a unique name.
        :param tools_strict:
            Whether to enable strict schema adherence for tool calls. Only use it with models that support it.
        :param timeout:
            The timeout for the GMI Cloud API call, in seconds.
        :param max_retries:
            Maximum number of retries to contact GMI Cloud after an internal error.
            If not set, it defaults to either the `OPENAI_MAX_RETRIES` environment variable, or 5.
        :param http_client_kwargs:
            A dictionary of keyword arguments to configure a custom `httpx.Client` or `httpx.AsyncClient`.
            For more information, see the [HTTPX documentation](https://www.python-httpx.org/api/#client).
        """
        super(GMICloudChatGenerator, self).__init__(  # noqa: UP008
            api_key=api_key,
            model=model,
            streaming_callback=streaming_callback,
            api_base_url=GMI_CLOUD_API_BASE_URL if api_base_url is None else api_base_url,
            generation_kwargs=generation_kwargs,
            tools=tools,
            tools_strict=tools_strict,
            timeout=timeout,
            max_retries=max_retries,
            http_client_kwargs=http_client_kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns:
            The serialized component as a dictionary.
        """
        callback_name = serialize_callable(self.streaming_callback) if self.streaming_callback else None
        generation_kwargs = self.generation_kwargs.copy()
        response_format = generation_kwargs.get("response_format")
        # A Pydantic model is converted to OpenAI's JSON schema format; a JSON schema is kept as it is.
        if response_format and isinstance(response_format, type) and issubclass(response_format, BaseModel):
            generation_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_format.__name__,
                    "strict": True,
                    "schema": to_strict_json_schema(response_format),
                },
            }

        # The superclass to_dict would serialize init parameters this component does not accept (for example
        # `organization`), so only this component's own parameters are serialized here.
        return default_to_dict(
            self,
            model=self.model,
            streaming_callback=callback_name,
            api_base_url=self.api_base_url,
            generation_kwargs=generation_kwargs,
            api_key=self.api_key.to_dict(),
            tools=serialize_tools_or_toolset(self.tools),
            tools_strict=self.tools_strict,
            timeout=self.timeout,
            max_retries=self.max_retries,
            http_client_kwargs=self.http_client_kwargs,
        )
