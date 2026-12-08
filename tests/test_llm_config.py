import pytest

from llm.config import get_provider
from llm.ollama_provider import OllamaProvider


def test_defaults_to_the_local_model_without_any_key():
    provider = get_provider(env={})
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "qwen3.5:4b"


def test_local_model_and_address_can_be_changed():
    provider = get_provider(env={"OLLAMA_MODEL": "qwen3.5:9b", "OLLAMA_URL": "http://other:1234"})
    assert provider.model == "qwen3.5:9b"
    assert provider.client.base_url.host == "other"


def test_empty_variables_fall_back_to_the_defaults():
    provider = get_provider(env={"LLM_PROVIDER": "", "OLLAMA_MODEL": "", "OLLAMA_URL": ""})
    assert provider.model == "qwen3.5:4b"
    assert provider.client.base_url.host == "localhost"


def test_explicit_name_beats_the_environment_variable():
    assert isinstance(get_provider("ollama", env={"LLM_PROVIDER": "gemini"}), OllamaProvider)


@pytest.mark.parametrize("name", ["gemini", "nvidia", "openai"])
def test_a_removed_or_unknown_provider_gives_a_clear_error(name):
    with pytest.raises(ValueError, match=f"{name}.*ollama"):
        get_provider(env={"LLM_PROVIDER": name})
