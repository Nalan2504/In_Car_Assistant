import pytest

from llm.config import get_provider
from llm.gemini_provider import GeminiProvider
from llm.nvidia_provider import NvidiaProvider
from llm.ollama_provider import OllamaProvider

ENV = {"GEMINI_API_KEY": "gem-secret-123", "NVIDIA_API_KEY": "nvapi-secret-456"}


def test_defaults_to_the_local_model_without_any_key():
    provider = get_provider(env={})
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "qwen3.5:4b"


def test_local_model_and_address_can_be_changed():
    provider = get_provider(env={"OLLAMA_MODEL": "qwen3.5:9b", "OLLAMA_URL": "http://other:1234"})
    assert provider.model == "qwen3.5:9b"
    assert provider.client.base_url.host == "other"


def test_llm_provider_variable_switches_to_gemini():
    provider = get_provider(env={**ENV, "LLM_PROVIDER": "gemini"})
    assert isinstance(provider, GeminiProvider)
    assert provider.model == "gemini-3.5-flash-lite"


def test_llm_provider_variable_switches_to_nvidia():
    provider = get_provider(env={**ENV, "LLM_PROVIDER": "nvidia"})
    assert isinstance(provider, NvidiaProvider)
    assert provider.model == "nvidia/nemotron-3.5-bolt-e4b"


def test_explicit_name_beats_the_environment_variable():
    provider = get_provider("nvidia", env={**ENV, "LLM_PROVIDER": "gemini"})
    assert isinstance(provider, NvidiaProvider)


def test_model_can_be_overridden_by_environment():
    provider = get_provider("gemini", env={**ENV, "GEMINI_MODEL": "gemini-flash-lite-latest"})
    assert provider.model == "gemini-flash-lite-latest"


def test_empty_model_variable_falls_back_to_the_default():
    provider = get_provider("gemini", env={**ENV, "GEMINI_MODEL": ""})
    assert provider.model == "gemini-3.5-flash-lite"


def test_unknown_provider_lists_the_valid_choices():
    with pytest.raises(ValueError, match="gemini.*nvidia"):
        get_provider("openai", env=ENV)


def test_missing_key_names_the_variable():
    with pytest.raises(ValueError, match="NVIDIA_API_KEY is not set"):
        get_provider("nvidia", env={"GEMINI_API_KEY": "x"})


def test_empty_key_counts_as_missing():
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        get_provider("gemini", env={"GEMINI_API_KEY": ""})


def test_error_messages_never_contain_the_key():
    with pytest.raises(ValueError) as error:
        get_provider("openai", env=ENV)
    assert "secret" not in str(error.value)
