from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Any, Dict, Union

from Utils.llm.ai_message import (
    AIMessageContent,
    TextAIMessageContent,
    ImageAIMessageContent,
    ToolCallAIMessageContent,
    ToolResponseAIMessageContent,
)


class FormatterProvider(Enum):
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI_RESPONSES = "openai_responses"
    OPENAI = "openai"


class MessageContentFormatter(ABC):
    @abstractmethod
    def format(self, content: AIMessageContent) -> List[Any]:
        pass


class MessageSerializer(ABC):
    @abstractmethod
    def serialize_messages(self, messages: List[Any], system_prompt: str, formatter_factory) -> List[Dict[str, Any]]:
        pass


class MessageSerializerFactory(ABC):
    @abstractmethod
    def create_text_formatter(self) -> MessageContentFormatter:
        pass

    @abstractmethod
    def create_image_formatter(self) -> MessageContentFormatter:
        pass

    @abstractmethod
    def create_tool_call_formatter(self) -> MessageContentFormatter:
        pass

    @abstractmethod
    def create_tool_response_formatter(self) -> MessageContentFormatter:
        pass

    @abstractmethod
    def create_message_serializer(self) -> MessageSerializer:
        pass

    @abstractmethod
    def format_tools(self, tools) -> Any:
        pass

    def format_content(self, content: AIMessageContent) -> List[Any]:
        if isinstance(content, TextAIMessageContent):
            return self.create_text_formatter().format(content)
        elif isinstance(content, ImageAIMessageContent):
            return self.create_image_formatter().format(content)
        elif isinstance(content, ToolCallAIMessageContent):
            return self.create_tool_call_formatter().format(content)
        elif isinstance(content, ToolResponseAIMessageContent):
            return self.create_tool_response_formatter().format(content)
        else:
            raise ValueError(f"Unknown content type: {type(content)}")

    def serialize_messages(self, messages: List[Any], system_prompt: str) -> List[Dict[str, Any]]:
        return self.create_message_serializer().serialize_messages(messages, system_prompt, self)
