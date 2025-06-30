from typing import List, Any, Dict, Union
from anthropic.types import (
    TextBlockParam,
    ImageBlockParam,
    Base64ImageSourceParam,
    ToolUseBlockParam,
    ToolResultBlockParam,
)
from Utils.llm.ai_message import (
    TextAIMessageContent,
    ImageAIMessageContent,
    ToolCallAIMessageContent,
    ToolResponseAIMessageContent,
)
from Utils.llm.message_formatter import MessageContentFormatter, MessageSerializer, MessageSerializerFactory


class AnthropicTextMessageFormatter(MessageContentFormatter):
    def format(self, content: TextAIMessageContent) -> List[TextBlockParam]:
        return [TextBlockParam(text=content.text, type="text")]


class AnthropicImageMessageFormatter(MessageContentFormatter):
    def format(self, content: ImageAIMessageContent) -> List[Union[TextBlockParam, ImageBlockParam]]:
        return [
            TextBlockParam(text=f"Next image file name: {content.file_name}", type="text"),
            ImageBlockParam(
                type="image",
                source=Base64ImageSourceParam(type="base64", data=content.to_base64(), media_type=content.media_type()),
            ),
        ]


class AnthropicToolCallMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolCallAIMessageContent) -> List[ToolUseBlockParam]:
        return [
            ToolUseBlockParam(
                type="tool_use",
                name=content.name,
                input=content.arguments,
                id=content.id,
            )
        ]


class AnthropicToolResponseMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolResponseAIMessageContent) -> List[Any]:
        return [
            ToolResultBlockParam(
                type="tool_result",
                content=content.result,
                tool_use_id=content.id,
            )
        ]


class AnthropicMessageSerializer(MessageSerializer):
    def serialize_messages(self, messages: List[Any], system_prompt: str, formatter_factory) -> List[Dict[str, Any]]:
        result = []
        for message in messages:
            if hasattr(message, "role") and hasattr(message, "content"):
                api_content = []
                for content in message.content:
                    api_content.extend(formatter_factory.format_content(content))
                result.append({"role": message.role, "content": api_content})
        return result


class AnthropicSerializerFactory(MessageSerializerFactory):
    def create_text_formatter(self) -> MessageContentFormatter:
        return AnthropicTextMessageFormatter()

    def create_image_formatter(self) -> MessageContentFormatter:
        return AnthropicImageMessageFormatter()

    def create_tool_call_formatter(self) -> MessageContentFormatter:
        return AnthropicToolCallMessageFormatter()

    def create_tool_response_formatter(self) -> MessageContentFormatter:
        return AnthropicToolResponseMessageFormatter()

    def create_message_serializer(self) -> MessageSerializer:
        return AnthropicMessageSerializer()

    def format_tools(self, tools) -> Any:
        if tools is None:
            return None
        return tools.to_anthropic_format()
