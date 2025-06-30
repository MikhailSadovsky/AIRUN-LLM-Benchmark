"""
Common interfaces and base classes for LLM providers.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from Utils.llm.ai_message import AIMessage
from Utils.llm.ai_tool import AIToolSet


class BaseProvider(ABC):
    """Abstract base class for all LLM providers."""

    @abstractmethod
    def request_data(
        self,
        system_prompt: str,
        messages: List[AIMessage],
        model_config: Dict[str, Any],
        tools: Optional[AIToolSet] = None,
    ) -> Dict[str, Any]:
        """
        Make a request to the provider's API.

        Args:
            system_prompt: System prompt for the model
            messages: List of messages with role and content
            model_config: Model configuration dictionary
            tools: Optional tools to use

        Returns:
            Dictionary containing response content, thoughts, and token usage
        """
        pass
