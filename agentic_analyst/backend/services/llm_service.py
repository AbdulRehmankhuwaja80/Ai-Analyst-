"""
LLM Service — Ollama via langchain-ollama (LangChain v1.x compatible)
"""
import os
import logging
from functools import lru_cache
from langchain_ollama import OllamaLLM, ChatOllama

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME      = os.getenv("OLLAMA_MODEL", "llama3")


@lru_cache(maxsize=1)
def get_llm() -> OllamaLLM:
    logger.info("Initialising OllamaLLM: model=%s", MODEL_NAME)
    return OllamaLLM(
        base_url=OLLAMA_BASE_URL,
        model=MODEL_NAME,
        temperature=0.1,
    )


@lru_cache(maxsize=1)
def get_chat_llm() -> ChatOllama:
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=MODEL_NAME,
        temperature=0.2,
    )
