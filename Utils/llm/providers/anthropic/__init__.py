"""
Anthropic provider implementation.
"""

from typing import List, Dict, Any, Optional
from Utils.llm.ai_tool import AIToolSet
from Utils.llm.ai_message import AIMessage
from Utils.llm.providers.anthropic.provider import AnthropicProvider


# Legacy function for backward compatibility
def request_data(
    system_prompt: str, messages: List[AIMessage], model_config: Dict[str, Any], tools: Optional[AIToolSet] = None
) -> Dict[str, Any]:
    """Legacy function for backward compatibility."""
    provider = AnthropicProvider()
    return provider.request_data(system_prompt, messages, model_config, tools)
