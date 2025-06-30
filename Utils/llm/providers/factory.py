"""
Factory functions for creating provider-specific formatters and serializers.
"""

from Utils.llm.message_formatter import FormatterProvider


def get_provider_factory(provider: FormatterProvider):
    """
    Get the appropriate factory for the given provider.

    Args:
        provider: The provider type

    Returns:
        The appropriate serializer factory instance
    """
    if provider == FormatterProvider.ANTHROPIC:
        from Utils.llm.providers.anthropic.formatter import AnthropicSerializerFactory

        return AnthropicSerializerFactory()
    elif provider == FormatterProvider.GEMINI:
        from Utils.llm.providers.gemini.formatter import GeminiSerializerFactory

        return GeminiSerializerFactory()
    elif provider == FormatterProvider.OPENAI:
        from Utils.llm.providers.openai.formatter import OpenAISerializerFactory

        return OpenAISerializerFactory()
    elif provider == FormatterProvider.OPENAI_RESPONSES:
        from Utils.llm.providers.openai.formatter import OpenAIResponsesSerializerFactory

        return OpenAIResponsesSerializerFactory()
    else:
        raise ValueError(f"Unknown provider: {provider}")
