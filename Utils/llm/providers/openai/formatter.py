from typing import List, Any, Dict
from openai.types.responses import (
    ResponseInputContentParam,
    ResponseInputTextParam,
    ResponseInputImageParam,
    ResponseFunctionToolCallParam,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from Utils.llm.ai_message import (
    TextAIMessageContent,
    ImageAIMessageContent,
    ToolCallAIMessageContent,
    ToolResponseAIMessageContent,
)
from Utils.llm.message_formatter import MessageContentFormatter, MessageSerializer, MessageSerializerFactory


class OpenAITextMessageFormatter(MessageContentFormatter):
    def format(self, content: TextAIMessageContent) -> List[Dict[str, Any]]:
        return [{"type": "text", "text": content.text}]


class OpenAIImageMessageFormatter(MessageContentFormatter):
    def format(self, content: ImageAIMessageContent) -> List[Dict[str, Any]]:
        return [
            {"type": "text", "text": f"Next image filename: {content.file_name}"},
            {"type": "image_url", "image_url": {"url": content.to_base64_url()}},
        ]


class OpenAIToolCallMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolCallAIMessageContent) -> List[Dict[str, Any]]:
        # ToDo: Implement OpenAI tool call formatting
        return []


class OpenAIToolResponseMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolResponseAIMessageContent) -> List[Dict[str, Any]]:
        # ToDo: Implement OpenAI tool response formatting
        return []


class OpenAIMessageSerializer(MessageSerializer):
    def serialize_messages(self, messages: List[Any], system_prompt: str, formatter_factory) -> List[Dict[str, Any]]:
        result = []
        for message in messages:
            if hasattr(message, "role") and hasattr(message, "content"):
                api_content = []
                for content in message.content:
                    api_content.extend(formatter_factory.format_content(content))
                result.append({"role": message.role, "content": api_content})
        return result


class OpenAISerializerFactory(MessageSerializerFactory):
    def create_text_formatter(self) -> MessageContentFormatter:
        return OpenAITextMessageFormatter()

    def create_image_formatter(self) -> MessageContentFormatter:
        return OpenAIImageMessageFormatter()

    def create_tool_call_formatter(self) -> MessageContentFormatter:
        return OpenAIToolCallMessageFormatter()

    def create_tool_response_formatter(self) -> MessageContentFormatter:
        return OpenAIToolResponseMessageFormatter()

    def create_message_serializer(self) -> MessageSerializer:
        return OpenAIMessageSerializer()

    def format_tools(self, tools) -> Any:
        if tools is None:
            return None
        return tools.to_openai_format()


class OpenAIResponsesTextMessageFormatter(MessageContentFormatter):
    def format(self, content: TextAIMessageContent) -> List[ResponseInputContentParam]:
        return [ResponseInputTextParam(type="input_text", text=content.text)]


class OpenAIResponsesImageMessageFormatter(MessageContentFormatter):
    def format(self, content: ImageAIMessageContent) -> List[ResponseInputContentParam]:
        return [
            ResponseInputTextParam(type="input_text", text=f"Next image filename: {content.file_name}"),
            ResponseInputImageParam(type="input_image", image_url=content.to_base64_url(), detail="auto"),
        ]


class OpenAIResponsesToolCallMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolCallAIMessageContent) -> List[ResponseFunctionToolCallParam]:
        return [
            ResponseFunctionToolCallParam(
                type="function_call",
                call_id=content.id,
                name=content.name,
                arguments=f"{content.arguments}",
            )
        ]


class OpenAIResponsesToolResponseMessageFormatter(MessageContentFormatter):
    def format(self, content: ToolResponseAIMessageContent) -> List[FunctionCallOutput]:
        return [
            FunctionCallOutput(
                type="function_call_output",
                call_id=content.id,
                output=content.result,
            )
        ]


class OpenAIResponsesMessageSerializer(MessageSerializer):
    def serialize_messages(self, messages: List[Any], system_prompt: str, formatter_factory) -> List[Dict[str, Any]]:
        result = [{"role": "developer", "content": [{"type": "input_text", "text": system_prompt}]}]
        for message in messages:
            if hasattr(message, "role") and hasattr(message, "content"):
                api_message_content = []
                for content in message.content:
                    api_message_content.extend(formatter_factory.format_content(content))
                result.append({"role": message.role, "content": api_message_content})
            elif hasattr(message, "type"):
                if message.type == "function_call":
                    result.append(
                        {
                            "type": "function_call",
                            "id": message.id,
                            "call_id": message.call_id,
                            "name": message.name,
                            "arguments": message.arguments,
                        }
                    )
                elif message.type == "function_call_output":
                    result.append(
                        {"type": "function_call_output", "call_id": message.call_id, "output": message.output}
                    )
                elif message.type == "reasoning":
                    result.append({"type": "reasoning", "id": message.id, "summary": message.summary})
        return result


class OpenAIResponsesSerializerFactory(MessageSerializerFactory):
    def create_text_formatter(self) -> MessageContentFormatter:
        return OpenAIResponsesTextMessageFormatter()

    def create_image_formatter(self) -> MessageContentFormatter:
        return OpenAIResponsesImageMessageFormatter()

    def create_tool_call_formatter(self) -> MessageContentFormatter:
        return OpenAIResponsesToolCallMessageFormatter()

    def create_tool_response_formatter(self) -> MessageContentFormatter:
        return OpenAIResponsesToolResponseMessageFormatter()

    def create_message_serializer(self) -> MessageSerializer:
        return OpenAIResponsesMessageSerializer()

    def format_tools(self, tools) -> Any:
        if tools is None:
            return None
        return tools.to_openai_responses_format()
