"""Thin wrapper around the Anthropic chat model so tests can swap it out easily."""

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from legal_rag.config import get_settings


def get_llm() -> ChatAnthropic:
    # No temperature is passed: newer Claude models reject non-default values, and the strict
    # quote and entailment checks do not rely on sampling settings.
    return ChatAnthropic(model=get_settings().model, max_tokens=4096, max_retries=3)


def structured(schema: type[BaseModel]):
    """Return a runnable whose .invoke(messages) yields an instance of `schema`."""
    return get_llm().with_structured_output(schema, method=get_settings().structured_method)
