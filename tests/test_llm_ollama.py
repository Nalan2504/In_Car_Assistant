import json

import httpx
import pytest

from llm.ollama_provider import OllamaProvider
from llm.resilient import classify
from llm.types import Message

USER = Message(role="user", content="Lock the car")


def provider_for(handler):
    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaProvider("test-model", client=client)


def reply(content="hi", reason="stop", **extra):
    return httpx.Response(200, json={"model": "test-model", "message": {"role": "assistant", "content": content},
                                     "done_reason": reason, "prompt_eval_count": 11, "eval_count": 4, **extra})


def test_request_has_system_first_thinking_off_and_the_token_limit():
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        return reply()

    provider_for(handler).generate([USER], system="Be brief.", max_tokens=77)
    path, body = sent[0]
    assert path == "/api/chat"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["think"] is False and body["stream"] is False
    assert body["options"]["num_predict"] == 77
    assert body["options"]["num_ctx"] >= 8192


def test_reply_becomes_the_shared_result():
    result = provider_for(lambda request: reply("Locked.")).generate([USER])
    assert (result.text, result.provider, result.model) == ("Locked.", "ollama", "test-model")
    assert (result.input_tokens, result.output_tokens, result.stop_reason) == (11, 4, "end_turn")


def test_cut_off_empty_reply_is_reported_not_crashed():
    result = provider_for(lambda request: reply(None, reason="length")).generate([USER])
    assert (result.text, result.stop_reason) == ("", "max_tokens")


def test_missing_model_is_a_permanent_failure():
    provider = provider_for(lambda request: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(httpx.HTTPStatusError) as error:
        provider.generate([USER])
    assert classify(error.value) == "permanent"


def test_ollama_not_running_is_a_transient_failure():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(httpx.ConnectError) as error:
        provider_for(handler).generate([USER])
    assert classify(error.value) == "transient"
