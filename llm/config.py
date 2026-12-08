import os

from dotenv import load_dotenv

from llm.base import LLMProvider
from llm.gemini_provider import GeminiProvider
from llm.nvidia_provider import NvidiaProvider
from llm.ollama_provider import DEFAULT_URL, OllamaProvider

OLLAMA_MODEL = "qwen3.5:4b"

CLOUD_PROVIDERS = {
    "gemini": (GeminiProvider, "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "nvidia": (NvidiaProvider, "NVIDIA_API_KEY", "NVIDIA_MODEL", "nvidia/nemotron-3.5-bolt-e4b"),
}


def get_provider(name: str | None = None, env: dict | None = None) -> LLMProvider:
    if env is None:
        load_dotenv()
        env = os.environ
    name = name or env.get("LLM_PROVIDER") or "ollama"
    if name == "ollama":
        return OllamaProvider(env.get("OLLAMA_MODEL") or OLLAMA_MODEL, base_url=env.get("OLLAMA_URL") or DEFAULT_URL)
    if name not in CLOUD_PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted([*CLOUD_PROVIDERS, 'ollama'])}")
    provider_class, key_var, model_var, default_model = CLOUD_PROVIDERS[name]
    api_key = env.get(key_var)
    if not api_key:
        raise ValueError(f"{key_var} is not set")
    return provider_class(model=env.get(model_var) or default_model, api_key=api_key)
