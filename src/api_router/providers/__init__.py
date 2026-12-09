"""Provider implementations."""

from ..config import ProviderConfig
from .anthropic import AnthropicProvider
from .base import Provider
from .openai_compat import OpenAICompatProvider


def make_provider(config: ProviderConfig) -> Provider:
    if config.kind == "anthropic":
        return AnthropicProvider(config)
    return OpenAICompatProvider(config)


__all__ = ["Provider", "make_provider"]
