"""
Provider-specific exceptions.
"""


class ProviderError(Exception):
    """Base exception for provider-related errors."""

    pass


class ClientInitializationError(ProviderError):
    """Raised when client initialization fails."""

    pass


class MessageFormattingError(ProviderError):
    """Raised when message formatting fails."""

    pass


class ResponseParsingError(ProviderError):
    """Raised when response parsing fails."""

    pass


class ConfigurationError(ProviderError):
    """Raised when provider configuration is invalid."""

    pass
