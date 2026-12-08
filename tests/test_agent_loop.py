import json

import httpx
import pytest

from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.vehicle_client import VehicleClient
from llm.base import LLMProvider
from llm.call_log import CallLog
from llm.fake import FakeProvider
from llm.resilient import ResilientProvider
from llm.types import Message


def call(tool, **arguments):
    return json.dumps({"thought": f"use {tool}", "action": {"tool": tool, "arguments": arguments}})


def final(text):
    return json.dumps({"thought": "done", "final_answer": text})


def build(client, replies, **kwargs):
    llm = FakeProvider(replies)
    log = CallLog()
    agent = Agent(llm, ToolExecutor(VehicleClient(client), sleep=lambda seconds: None), log=log, **kwargs)
    return agent, llm, log


def test_a_question_without_tools_is_answered_directly(client):
    agent, llm, _ = build(client, [final("Hello!")])
    run = agent.run("Hi")
    assert (run.answer, run.stop_reason, run.steps) == ("Hello!", "final", [])
    assert len(llm.calls) == 1


def test_a_multi_step_question_reads_the_range_then_answers(client):
    agent, llm, _ = build(client, [call("get_range_km"), final("Yes, 320 km is enough for 200 km.")])
    run = agent.run("Is my battery enough for 200 km?")
    assert run.stop_reason == "final"
    assert [step["tool"] for step in run.steps] == ["get_range_km"]
    second_call = llm.calls[1]["messages"]
    assert second_call[-1].content == 'Observation: {"ok": true, "result": {"range_km": 320.0}}'
    assert second_call[-2].role == "assistant"


def test_a_write_tool_changes_the_car(client, car):
    agent, _, _ = build(client, [call("set_cabin_temperature", celsius=23), final("Set to 23 °C.")])
    run = agent.run("Make it 23 degrees")
    assert car.cabin_temp_celsius == 23
    assert run.steps[0]["write"] is True and run.steps[0]["ok"] is True


def test_an_unknown_tool_becomes_an_error_observation_and_the_run_continues(client, car):
    agent, llm, _ = build(client, [call("open_trunk"), call("get_battery_level"), final("80%")])
    run = agent.run("Open the trunk")
    assert run.stop_reason == "final"
    assert run.steps[0]["rejected"] is True
    assert "unknown tool" in llm.calls[1]["messages"][-1].content
    assert len(run.steps) == 2


def test_invalid_arguments_never_reach_the_car(client, car):
    agent, llm, _ = build(client, [call("set_cabin_temperature", celsius=99), final("That is too hot.")])
    run = agent.run("Make it 99 degrees")
    assert car.cabin_temp_celsius == 21.0
    assert run.steps[0]["rejected"] is True
    assert "celsius" in llm.calls[1]["messages"][-1].content


def test_an_api_conflict_is_reported_back_to_the_model(client, car):
    car.battery_percent = 100
    agent, llm, _ = build(client, [call("start_charging"), final("The battery is already full.")])
    asked = agent.run("Start charging")
    run = agent.run("yes", history=asked.messages, pending=asked.pending)
    assert car.is_charging is False
    assert "battery is already full" in llm.calls[1]["messages"][-1].content
    assert run.steps[0]["ok"] is False and run.steps[0]["status"] == 409


def test_the_loop_stops_at_the_step_limit(client):
    agent, llm, _ = build(client, [call("get_battery_level")] * 10, max_steps=3)
    run = agent.run("Keep checking forever")
    assert run.stop_reason == "max_steps"
    assert len(run.steps) == 3 and len(llm.calls) == 3
    assert run.answer


def test_unusable_model_output_ends_the_run_without_crashing(client):
    agent, _, log = build(client, ["not json", "still not json"])
    run = agent.run("Hi")
    assert run.stop_reason == "llm_failed" and run.answer
    assert log.of("agent_stop")[0]["reason"] == "llm_failed"


class Down(LLMProvider):
    name = "down"

    def generate(self, messages, system=None, max_tokens=1024):
        error = Exception("server error")
        error.status_code = 500
        raise error


def test_every_provider_failing_ends_the_run_without_crashing(client):
    llm = ResilientProvider([Down()], max_attempts=2, sleep=lambda seconds: None)
    agent = Agent(llm, ToolExecutor(VehicleClient(client)))
    run = agent.run("Hi")
    assert run.stop_reason == "llm_failed"


@pytest.mark.parametrize("bad", [
    json.dumps({"thought": "x", "action": {"tool": "get_range_km"}, "final_answer": "both"}),
    json.dumps({"thought": "x"}),
])
def test_a_step_with_both_or_neither_is_repaired(client, bad):
    agent, llm, _ = build(client, [bad, final("ok")])
    run = agent.run("Hi")
    assert run.answer == "ok" and len(llm.calls) == 2
    assert "invalid" in llm.calls[1]["messages"][-1].content


@pytest.mark.parametrize("action", [{"final_answer": "How many degrees?"}, {"tool": None, "final_answer": "How many degrees?"}])
def test_an_answer_placed_inside_action_is_still_understood(client, action):
    agent, llm, _ = build(client, [json.dumps({"thought": "ask", "action": action})])
    run = agent.run("Make it warmer")
    assert (run.answer, run.stop_reason, run.steps) == ("How many degrees?", "final", [])
    assert len(llm.calls) == 1


def test_an_action_with_both_a_tool_and_an_answer_is_not_turned_into_an_answer(client, car):
    mixed = json.dumps({"thought": "x", "action": {"tool": "lock_doors", "final_answer": "Locked."}})
    car.locked = False
    agent, _, _ = build(client, [mixed, final("Locked.")])
    run = agent.run("Lock the car")
    assert [step["tool"] for step in run.steps] == ["lock_doors"] and car.locked is True


def test_a_tool_call_without_arguments_is_accepted(client):
    reply = json.dumps({"thought": "x", "action": {"tool": "get_battery_level"}})
    agent, _, _ = build(client, [reply, final("80%")])
    assert agent.run("Battery?").steps[0]["ok"] is True


def test_history_is_sent_to_the_model_and_extended(client):
    history = [Message(role="user", content="Hi"), Message(role="assistant", content="Hello")]
    agent, llm, _ = build(client, [final("Fine.")])
    run = agent.run("How are you?", history=history)
    assert llm.calls[0]["messages"][:2] == history
    assert run.messages[-1] == Message(role="assistant", content="Fine.")
    assert len(run.messages) == 4


def test_the_system_prompt_lists_the_tools_and_the_format(client):
    agent, llm, _ = build(client, [final("hi")])
    agent.run("Hi")
    system = llm.calls[0]["system"]
    assert "set_cabin_temperature" in system and "Observation" in system and "final_answer" in system


def test_the_system_prompt_says_to_ask_before_a_vague_temperature_change(client):
    agent, llm, _ = build(client, [final("hi")])
    agent.run("Hi")
    assert "Never choose the amount yourself" in llm.calls[0]["system"]


def test_tool_calls_are_logged_with_their_write_flag(client):
    agent, _, log = build(client, [call("get_battery_level"), call("lock_doors"), final("done")])
    agent.run("Check and lock")
    events = log.of("tool_call")
    assert [(event["tool"], event["write"]) for event in events] == [("get_battery_level", False), ("lock_doors", True)]
    assert log.summary()["tool_calls"] == 2


class TimingOutHttp:
    def __init__(self):
        self.requests = 0

    def request(self, method, url, json=None, headers=None):
        self.requests += 1
        raise httpx.ReadTimeout("slow")


def test_a_timed_out_write_is_not_repeated_and_the_model_is_told(client):
    http = TimingOutHttp()
    llm = FakeProvider([call("unlock_doors"), final("I could not confirm that. Let me check the car.")])
    agent = Agent(llm, ToolExecutor(VehicleClient(http), sleep=lambda seconds: None))
    asked = agent.run("Unlock the car")
    run = agent.run("yes", history=asked.messages, pending=asked.pending)
    assert http.requests == 1
    assert run.steps[0]["outcome_unknown"] is True
    assert "outcome_unknown" in llm.calls[1]["messages"][-1].content


def test_the_same_write_succeeds_only_once_per_request(client, car):
    warmer = call("change_cabin_temperature", by_degrees=2)
    agent, llm, _ = build(client, [warmer, warmer, final("It is 23 °C.")])
    run = agent.run("2 degrees warmer")
    assert car.cabin_temp_celsius == 23
    assert [step["ok"] for step in run.steps] == [True, False]
    assert "already done" in llm.calls[2]["messages"][-1].content


def test_the_same_write_is_allowed_again_in_the_next_request(client, car):
    warmer = call("change_cabin_temperature", by_degrees=2)
    agent, _, _ = build(client, [warmer, final("23"), warmer, final("25")])
    first = agent.run("2 degrees warmer")
    agent.run("again", history=first.messages)
    assert car.cabin_temp_celsius == 25


def test_a_failed_write_may_be_tried_again(client, car):
    car.cabin_temp_celsius = 27
    agent, _, _ = build(client, [
        call("change_cabin_temperature", by_degrees=2), call("change_cabin_temperature", by_degrees=-1),
        call("change_cabin_temperature", by_degrees=2), final("28"),
    ])
    agent.run("Try")
    assert car.cabin_temp_celsius == 28


def test_a_run_that_fails_after_a_change_says_what_changed(client, car):
    agent, _, _ = build(client, [call("lock_doors"), "not json", "not json"])
    assert agent.run("Lock the car").answer.startswith("Done: lock doors.")
