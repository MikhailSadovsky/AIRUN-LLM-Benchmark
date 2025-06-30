"""
Anthropic provider implementation.
"""

from typing import List, Dict, Any, Optional
from anthropic import AnthropicVertex

from Utils.llm.ai_tool import AIToolSet
from Utils.llm.ai_message import AIMessage
from Utils.llm.providers.factory import get_provider_factory
from Utils.llm.message_formatter import FormatterProvider
from Utils.llm.providers.common import BaseProvider


class AnthropicProvider(BaseProvider):
    """Anthropic Vertex AI provider implementation."""

    def request_data(
        self,
        system_prompt: str,
        messages: List[AIMessage],
        model_config: Dict[str, Any],
        tools: Optional[AIToolSet] = None,
    ) -> Dict[str, Any]:
        """
        Request data from Anthropic Vertex AI API.

        Args:
            system_prompt: System prompt for the model
            messages: List of messages with role and content
            model_config: Model configuration
            tools: Set of AI tools to be used in the request

        Returns:
            Dictionary containing response content, thoughts, and token usage

        Raises:
            Exception: If API request fails or configuration is invalid
        """
        try:
            client = AnthropicVertex(region=model_config["region"], project_id=model_config["project_id"])
        except Exception as e:
            raise Exception(f"Failed to initialize Anthropic Vertex client: {e}")

        text_content: Optional[str] = None
        thinking_content: Optional[str] = None
        tool_calls: List[Any] = []

        formatter_factory = get_provider_factory(FormatterProvider.ANTHROPIC)

        api_messages = []
        for message in messages:
            api_content = []
            for content in message.content:
                try:
                    formatted_content = formatter_factory.format_content(content)
                    api_content.extend(formatted_content)
                except ValueError as e:
                    print(f"Anthropic Vertex API: {e}")

            api_messages.append({"role": message.role, "content": api_content})

        with client.messages.stream(
            max_tokens=model_config["max_tokens"],
            temperature=model_config["temperature"],
            system=system_prompt,
            messages=api_messages,
            thinking=model_config["thinking"],
            model=model_config["model_id"],
            tools=formatter_factory.format_tools(tools),
        ) as stream:
            message = stream.get_final_message()

            # Extract content from message
            for item in message.content:
                if item.type == "text":
                    text_content = item.text
                elif item.type == "thinking":
                    thinking_content = item.thinking
                elif item.type == "tool_use":
                    tool_calls.append(
                        {
                            "name": item.name,
                            "arguments": item.input,
                            "id": item.id,
                        }
                    )

        return {
            "content": text_content,
            "thoughts": thinking_content,
            "tool_calls": tool_calls,
            "tokens": {
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            },
        }
