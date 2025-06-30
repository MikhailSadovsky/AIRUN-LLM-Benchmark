"""
Provider factory registry for dynamic provider management.
"""

from typing import List, Dict, Any
from Utils.llm.providers.common import BaseProvider


class ProviderFactory:
    """Factory for creating provider instances."""

    _providers = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type):
        """Register a provider class."""
        cls._providers[name] = provider_class

    @classmethod
    def create_provider(cls, name: str, **kwargs) -> BaseProvider:
        """Create a provider instance."""
        if name not in cls._providers:
            raise ValueError(f"Unknown provider: {name}")
        return cls._providers[name](**kwargs)

    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get list of available provider names."""
        return list(cls._providers.keys())
