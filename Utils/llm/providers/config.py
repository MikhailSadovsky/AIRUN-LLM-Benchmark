"""
Provider configuration management.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass
from Utils.llm.config import google_ai_api_key, default_temperature


@dataclass
class ProviderConfig:
    """Base configuration for providers."""

    model_id: str
    max_tokens: int
    temperature: float = default_temperature


@dataclass
class AnthropicConfig(ProviderConfig):
    """Anthropic-specific configuration."""

    region: str
    project_id: str
    thinking: bool = True


@dataclass
class GeminiConfig(ProviderConfig):
    """Gemini-specific configuration."""

    api_key: str = google_ai_api_key


class ConfigFactory:
    """Factory for creating provider configurations."""

    @staticmethod
    def create_anthropic_config(model_config: Dict[str, Any]) -> AnthropicConfig:
        """Create Anthropic configuration from dictionary."""
        return AnthropicConfig(
            model_id=model_config["model_id"],
            max_tokens=model_config["max_tokens"],
            region=model_config["region"],
            project_id=model_config["project_id"],
            temperature=model_config.get("temperature", default_temperature),
            thinking=model_config.get("thinking", True),
        )

    @staticmethod
    def create_gemini_config(model_config: Dict[str, Any]) -> GeminiConfig:
        """Create Gemini configuration from dictionary."""
        api_key = model_config.get("api_key", google_ai_api_key)
        if api_key is None:
            raise ValueError("API key is required for Gemini configuration")

        return GeminiConfig(
            model_id=model_config["model_id"],
            max_tokens=model_config["max_tokens"],
            temperature=model_config.get("temperature", default_temperature),
            api_key=api_key,
        )
