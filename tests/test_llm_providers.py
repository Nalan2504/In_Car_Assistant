import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from llm.gemini_provider import GeminiProvider
from llm.nvidia_provider import NvidiaProvider
from llm.types import Message

USER = Message(role="user", content="Lock the car")
ASSISTANT = Message(role="assistant", content="Done")


def gemini_response(text="hi", prompt=5, out=3, thoughts=0, finish="STOP", candidates=True):
    candidate = SimpleNamespace(finish_reason=SimpleNamespace(name=finish))
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=out, thoughts_token_count=thoughts),
        candidates=[candidate] if candidates else None,
    )


class FakeGeminiClient:
    def __init__(self, response, delay=0.0):
        self.response = response
        self.delay = delay
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        time.sleep(self.delay)
        return self.response


def nvidia_response(content="hi", prompt=5, out=3, finish="stop", model="nvidia/fake"):
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=out),
    )


class FakeNvidiaClient:
    def __init__(self, response, delay=0.0):
        self.response = response
        self.delay = delay
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        time.sleep(self.delay)
        return self.response


def gemini(response=None, **kwargs):
    client = FakeGeminiClient(response or gemini_response(), **kwargs)
    return GeminiProvider(model="gemini-test", client=client), client


def nvidia(response=None, **kwargs):
    client = FakeNvidiaClient(response or nvidia_response(), **kwargs)
    return NvidiaProvider(model="nvidia/test", client=client), client


def test_gemini_maps_assistant_role_to_model():
    provider, client = gemini()
    provider.generate([USER, ASSISTANT, USER])
    roles = [content.role for content in client.calls[0]["contents"]]
    assert roles == ["user", "model", "user"]


def test_gemini_sends_system_prompt_and_token_limit():
    provider, client = gemini()
    provider.generate([USER], system="Be brief.", max_tokens=77)
    config = client.calls[0]["config"]
    assert config.system_instruction == "Be brief."
    assert config.max_output_tokens == 77
    assert client.calls[0]["model"] == "gemini-test"


def test_gemini_reports_latency_in_milliseconds():
    provider, _ = gemini(delay=0.03)
    result = provider.generate([USER])
    assert 30 <= result.latency_ms < 5000


def test_gemini_blocked_answer_becomes_empty_text():
    provider, _ = gemini(gemini_response(text=None, out=None, finish="SAFETY"))
    result = provider.generate([USER])
    assert result.text == ""
    assert result.output_tokens == 0
    assert result.stop_reason == "safety"


def test_gemini_counts_thinking_tokens_as_output():
    provider, _ = gemini(gemini_response(out=5, thoughts=195))
    assert provider.generate([USER]).output_tokens == 200


@pytest.mark.parametrize("raw, expected", [("STOP", "end_turn"), ("MAX_TOKENS", "max_tokens"), ("SAFETY", "safety")])
def test_gemini_stop_reasons_use_the_shared_vocabulary(raw, expected):
    provider, _ = gemini(gemini_response(finish=raw))
    assert provider.generate([USER]).stop_reason == expected


def test_gemini_survives_a_response_without_candidates():
    provider, _ = gemini(gemini_response(text=None, candidates=False))
    assert provider.generate([USER]).stop_reason == "unknown"


def test_gemini_fills_the_result_fields():
    provider, _ = gemini(gemini_response(text="Locked.", prompt=11, out=4))
    result = provider.generate([USER])
    assert (result.text, result.provider, result.model) == ("Locked.", "gemini", "gemini-test")
    assert (result.input_tokens, result.output_tokens) == (11, 4)


def test_nvidia_puts_the_system_message_first():
    provider, client = nvidia()
    provider.generate([USER, ASSISTANT, USER], system="Be brief.")
    payload = client.calls[0]["messages"]
    assert payload[0] == {"role": "system", "content": "Be brief."}
    assert [m["role"] for m in payload] == ["system", "user", "assistant", "user"]


def test_nvidia_without_system_sends_only_the_conversation():
    provider, client = nvidia()
    provider.generate([USER])
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Lock the car"}]
    assert client.calls[0]["max_tokens"] == 1024
    assert client.calls[0]["model"] == "nvidia/test"


def test_nvidia_reasoning_model_with_no_content_becomes_empty_text():
    provider, _ = nvidia(nvidia_response(content=None, out=200, finish="length"))
    result = provider.generate([USER])
    assert result.text == ""
    assert result.stop_reason == "max_tokens"


@pytest.mark.parametrize("raw, expected", [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "content_filter")])
def test_nvidia_stop_reasons_use_the_shared_vocabulary(raw, expected):
    provider, _ = nvidia(nvidia_response(finish=raw))
    assert provider.generate([USER]).stop_reason == expected


def test_nvidia_reports_latency_in_milliseconds():
    provider, _ = nvidia(delay=0.03)
    assert 30 <= provider.generate([USER]).latency_ms < 5000


def test_nvidia_fills_the_result_fields():
    provider, _ = nvidia(nvidia_response(content="Locked.", prompt=9, out=2, model="nvidia/real-name"))
    result = provider.generate([USER])
    assert (result.text, result.provider, result.model) == ("Locked.", "nvidia", "nvidia/real-name")
    assert (result.input_tokens, result.output_tokens) == (9, 2)


class Command(BaseModel):
    action: str


@pytest.mark.parametrize("make", [
    lambda: gemini(gemini_response(text='```json\n{"action": "lock"}\n```'))[0],
    lambda: nvidia(nvidia_response(content='{"action": "lock"}'))[0],
])
def test_structured_output_works_through_each_adapter(make):
    result = make().generate_structured([USER], Command)
    assert result.parsed == Command(action="lock")


def test_gemini_unknown_finish_reason_given_as_a_plain_string_does_not_crash():
    response = gemini_response(text="")
    response.candidates = [SimpleNamespace(finish_reason="MALFORMED_RESPONSE")]
    provider, _ = gemini(response)
    assert provider.generate([USER]).stop_reason == "malformed_response"
