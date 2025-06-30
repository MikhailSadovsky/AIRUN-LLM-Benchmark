from typing import List, Any, Dict
from google.genai import types as genai_types
from Utils.llm.ai_message import (
    TextAIMessageContent,
    ImageAIMessageContent,
    ToolCallAIMessageContent,
    ToolResponseAIMessageContent,
)
from Utils.llm.message_formatter import MessageContentFormatter, MessageSerializer, MessageSerializerFactory


class GeminiTextMessageFormatter(MessageContentFormatter):
    def format(self, content: TextAIMessageContent) -> List[Dict[str, Any]]:
        return [{"text": content.text}]


class GeminiImageMessageFormatter(MessageContentFormatter):
    def format(self, content: ImageAIMessageContent) -> List[Dict[str, Any]]:
        return [
            {"text": f"Next image file name: {content.file_name}"},
            {"inline_data": {"data": content.binary_content, "mime_type": content.media_type()}},
        ]


class GeminiToolCallMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolCallAIMessageContent) -> List[genai_types.Part]:
        return [genai_types.Part.from_function_call(name=content.name, args=content.arguments)]


class GeminiToolResponseMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolResponseAIMessageContent) -> List[genai_types.Part]:
        return [genai_types.Part.from_function_response(name=content.name, response={"result": content.result})]


class GeminiMessageSerializer(MessageSerializer):
    def serialize_messages(self, messages: List[Any], system_prompt: str, formatter_factory) -> List[Dict[str, Any]]:
        result = []
        for message in messages:
            if hasattr(message, "role") and hasattr(message, "content"):
                parts = []
                for content in message.content:
                    parts.extend(formatter_factory.format_content(content))
                result.append({"role": message.role, "parts": parts})
        return result


class GeminiSerializerFactory(MessageSerializerFactory):
    def create_text_formatter(self) -> MessageContentFormatter:
        return GeminiTextMessageFormatter()

    def create_image_formatter(self) -> MessageContentFormatter:
        return GeminiImageMessageFormatter()

    def create_tool_call_formatter(self) -> MessageContentFormatter:
        return GeminiToolCallMessageFormatter()

    def create_tool_response_formatter(self) -> MessageContentFormatter:
        return GeminiToolResponseMessageFormatter()

    def create_message_serializer(self) -> MessageSerializer:
        return GeminiMessageSerializer()

    def format_tools(self, tools) -> Any:
        if tools is None:
            return None
        return tools.to_gemini_format()
