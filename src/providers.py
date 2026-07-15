"""Provider adapters for the optional AI layer."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    api_key: str
    model: str
    temperature: float = 0.2

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip() and self.model.strip())


def get_chat_model(config: LLMConfig):
    """Create a LangChain chat model for the selected provider."""
    if not config.is_configured:
        return None
    if config.provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=config.api_key, model=config.model, temperature=config.temperature
        )
    if config.provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            google_api_key=config.api_key, model=config.model, temperature=config.temperature
        )
    raise ValueError(f"Unsupported provider: {config.provider}")


def get_embeddings(config: LLMConfig):
    """Return the matching embedding model for the in-memory FAISS index."""
    if not config.is_configured:
        raise ValueError("Configure an AI provider before starting Resume Chat.")
    if config.provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(api_key=config.api_key, model="text-embedding-3-small")
    if config.provider == "Gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            google_api_key=config.api_key,
            model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        )
    raise ValueError(f"Unsupported provider: {config.provider}")
