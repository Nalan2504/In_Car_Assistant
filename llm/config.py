import os

from dotenv import load_dotenv

from llm.base import LLMProvider
from llm.ollama_provider import DEFAULT_URL, OllamaProvider

DEFAULT_MODEL = "qwen3.5:4b"


def get_provider(name: str | None = None, env: dict | None = None) -> LLMProvider:
    if env is None:
        load_dotenv()
        env = os.environ
    name = name or env.get("LLM_PROVIDER") or "ollama"
    if name != "ollama":
        raise ValueError(f"unknown provider {name!r}; the only provider is 'ollama'")
    return OllamaProvider(env.get("OLLAMA_MODEL") or DEFAULT_MODEL, base_url=env.get("OLLAMA_URL") or DEFAULT_URL)
