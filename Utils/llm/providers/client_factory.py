"""
Factory for creating API clients for different providers.
"""

from typing import Dict, Any
from anthropic import AnthropicVertex
from google import genai


class ClientFactory:
    """Factory for creating provider-specific API clients."""

    @staticmethod
    def create_anthropic_client(model_config: Dict[str, Any]) -> AnthropicVertex:
        """Create Anthropic Vertex AI client."""
        try:
            return AnthropicVertex(region=model_config["region"], project_id=model_config["project_id"])
        except Exception as e:
            raise Exception(f"Failed to initialize Anthropic Vertex client: {e}")

    @staticmethod
    def create_gemini_client(api_key: str) -> genai.Client:
        """Create Gemini AI client."""
        try:
            return genai.Client(api_key=api_key)
        except Exception as e:
            raise Exception(f"Failed to initialize Gemini client: {e}")
