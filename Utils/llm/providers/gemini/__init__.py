"""
Gemini provider implementation.
"""

from typing import List, Dict, Any, Optional
from Utils.llm.ai_tool import AIToolSet
from Utils.llm.ai_message import AIMessage
from Utils.llm.providers.gemini.provider import GeminiProvider


# Legacy function for backward compatibility
def request_data(
    system_prompt: str, messages: List[AIMessage], model_config: Dict[str, Any], tools: Optional[AIToolSet] = None
) -> Dict[str, Any]:
    """Legacy function for backward compatibility."""
    provider = GeminiProvider()
    return provider.request_data(system_prompt, messages, model_config, tools)
