from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError

from llm.base import StructuredOutputError
from llm.fake import FakeProvider
from llm.types import LLMResult, Message

GOOD = '{"action": "lock", "reason": "driver left the car"}'


class Command(BaseModel):
    action: Literal["lock", "unlock"]
    reason: str


def ask(provider, **kwargs):
    return provider.generate_structured([Message(role="user", content="Lock the car")], Command, **kwargs)


def test_valid_json_is_parsed_on_the_first_try():
    provider = FakeProvider([GOOD])
    result = ask(provider)
    assert result.parsed == Command(action="lock", reason="driver left the car")
    assert len(provider.calls) == 1
    assert len(result.attempts) == 1


def test_json_wrapped_in_a_code_fence_is_accepted():
    provider = FakeProvider([f"```json\n{GOOD}\n```"])
    assert ask(provider).parsed.action == "lock"


def test_schema_is_sent_in_the_system_prompt():
    provider = FakeProvider([GOOD])
    ask(provider, system="You are a car assistant.")
    system = provider.calls[0]["system"]
    assert system.startswith("You are a car assistant.")
    assert "action" in system and "reason" in system


def test_invalid_reply_is_repaired_with_a_second_call():
    provider = FakeProvider(['{"action": "fly", "reason": "x"}', GOOD])
    result = ask(provider, max_repairs=1)
    assert result.parsed.action == "lock"
    assert len(provider.calls) == 2


def test_repair_prompt_contains_the_bad_reply_and_the_error():
    bad = '{"action": "fly", "reason": "x"}'
    provider = FakeProvider([bad, GOOD])
    ask(provider, max_repairs=1)
    second_call = provider.calls[1]["messages"]
    assert second_call[-2] == Message(role="assistant", content=bad)
    assert second_call[-1].role == "user"
    assert "action" in second_call[-1].content


def test_empty_reply_is_repaired_instead_of_crashing():
    provider = FakeProvider(["", GOOD])
    assert ask(provider, max_repairs=1).parsed.action == "lock"


def test_raises_when_all_repairs_are_used():
    provider = FakeProvider(["nope", "still nope", "no again"])
    with pytest.raises(StructuredOutputError):
        ask(provider, max_repairs=2)
    assert len(provider.calls) == 3


def test_zero_repairs_means_exactly_one_call():
    provider = FakeProvider(["nope"])
    with pytest.raises(StructuredOutputError):
        ask(provider, max_repairs=0)
    assert len(provider.calls) == 1


def test_message_rejects_an_unknown_role():
    with pytest.raises(ValidationError):
        Message(role="usr", content="hi")


def test_result_rejects_negative_token_counts():
    with pytest.raises(ValidationError):
        LLMResult(text="", provider="p", model="m", input_tokens=-1, output_tokens=0, stop_reason="end_turn", latency_ms=1.0)


def test_result_allows_empty_text():
    result = LLMResult(text="", provider="p", model="m", input_tokens=1, output_tokens=0, stop_reason="max_tokens", latency_ms=1.0)
    assert result.text == ""
