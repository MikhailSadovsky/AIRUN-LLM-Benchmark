"""
Shared response parsing utilities for LLM providers.
"""

from typing import List, Dict, Any, Optional


class ResponseParser:
    """Base class for parsing provider responses."""

    @staticmethod
    def extract_text_content(content_items: List[Any]) -> Optional[str]:
        """Extract text content from response items."""
        for item in content_items:
            if hasattr(item, "type") and item.type == "text":
                return item.text
            elif hasattr(item, "text") and item.text:
                return item.text
        return None

    @staticmethod
    def extract_thinking_content(content_items: List[Any]) -> Optional[str]:
        """Extract thinking/thoughts content from response items."""
        for item in content_items:
            if hasattr(item, "type") and item.type == "thinking":
                return item.thinking
            elif hasattr(item, "thought") and item.thought:
                return item.text
        return None

    @staticmethod
    def extract_tool_calls(content_items: List[Any]) -> List[Dict[str, Any]]:
        """Extract tool calls from response items."""
        tool_calls = []
        for item in content_items:
            if hasattr(item, "type") and item.type == "tool_use":
                tool_calls.append(
                    {
                        "name": item.name,
                        "arguments": item.input,
                        "id": item.id,
                    }
                )
            elif hasattr(item, "function_call") and item.function_call:
                tool_calls.append(
                    {
                        "name": item.function_call.name,
                        "arguments": item.function_call.args,
                        "id": item.function_call.id,
                    }
                )
        return tool_calls


class AnthropicResponseParser(ResponseParser):
    """Anthropic-specific response parser."""

    @staticmethod
    def parse_message(message) -> Dict[str, Any]:
        """Parse Anthropic message response."""
        text_content = None
        thinking_content = None
        tool_calls = []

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


class GeminiResponseParser(ResponseParser):
    """Gemini-specific response parser."""

    @staticmethod
    def parse_response(response) -> Dict[str, Any]:
        """Parse Gemini response."""
        text_content = None
        thinking_content = None
        tool_calls = []

        if (
            response.candidates
            and len(response.candidates) > 0
            and response.candidates[0].content
            and response.candidates[0].content.parts
        ):
            for part in response.candidates[0].content.parts:
                if part.thought:
                    thinking_content = part.text
                elif part.function_call:
                    tool_calls.append(
                        {
                            "name": part.function_call.name,
                            "arguments": part.function_call.args,
                            "id": part.function_call.id,
                        }
                    )
                elif part.text:
                    text_content = part.text

        metadata = response.usage_metadata
        return {
            "content": text_content,
            "thoughts": thinking_content,
            "tool_calls": tool_calls,
            "tokens": {
                "input_tokens": metadata.prompt_token_count if metadata else None,
                "output_tokens": (
                    (metadata.total_token_count - metadata.prompt_token_count)
                    if metadata and metadata.total_token_count and metadata.prompt_token_count
                    else None
                ),
                "reasoning_tokens": metadata.thoughts_token_count if metadata else 0,
            },
        }
