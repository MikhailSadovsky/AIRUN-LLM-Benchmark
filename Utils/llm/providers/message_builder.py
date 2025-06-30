"""
Message building utilities for different provider APIs.
"""

from typing import List, Dict, Any
from Utils.llm.ai_message import AIMessage
from Utils.llm.providers.factory import get_provider_factory
from Utils.llm.message_formatter import FormatterProvider


class MessageBuilder:
    """Base class for building provider-specific messages."""

    @staticmethod
    def build_anthropic_messages(messages: List[AIMessage], formatter_factory) -> List[Dict[str, Any]]:
        """Build messages for Anthropic API."""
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

        return api_messages

    @staticmethod
    def build_gemini_messages(messages: List[AIMessage], formatter_factory) -> List[Dict[str, Any]]:
        """Build messages for Gemini API."""
        contents = []
        for message in messages:
            parts = []
            for content in message.content:
                try:
                    formatted_content = formatter_factory.format_content(content)
                    parts.extend(formatted_content)
                except ValueError as e:
                    print(f"Gemini Vertex API: {e}")

            contents.append(
                {
                    "role": message.role,
                    "parts": parts,
                }
            )

        return contents
