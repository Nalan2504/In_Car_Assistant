import json
from pathlib import Path

import pytest

from agent.loop import AgentRun
from agent.tools import TOOLS
from eval.run_agent_eval import DEFAULT_CASES, load_cases, run_case
from eval.scoring import check_case, summarise
from llm.fake import FakeProvider
from vehicle_api.state import Car

CASES = load_cases(DEFAULT_CASES)
CAR_FIELDS = {"battery_percent", "locked", "cabin_temp_celsius", "destination", "is_charging"}


def step(tool, ok=True, **arguments):
    return {"tool": tool, "arguments": arguments, "ok": ok, "rejected": False}


def finished(answer="done", *steps):
    return AgentRun(answer, "final", list(steps), [])


def test_there_are_twenty_four_cases_with_unique_ids():
    assert len(CASES) == 24
    assert len({case["id"] for case in CASES}) == 24


def test_every_case_only_uses_known_tools_and_car_fields():
    for case in CASES:
        assert case["request"]
        assert set(case.get("setup", {})) <= CAR_FIELDS, case["id"]
        assert set(case.get("expected_state", {})) <= CAR_FIELDS, case["id"]
        names = case.get("expected_reads", []) + case.get("forbidden_tools", []) + [w["tool"] for w in case.get("expected_writes", [])]
        assert set(names) <= set(TOOLS), case["id"]


def test_a_run_that_meets_every_expectation_succeeds():
    case = {"expected_writes": [{"tool": "set_cabin_temperature", "arguments": {"celsius": 22}}],
            "expected_state": {"cabin_temp_celsius": 22}, "answer_contains_any": ["22"]}
    result = check_case(case, finished("Set to 22 degrees", step("set_cabin_temperature", celsius=22)), Car(cabin_temp_celsius=22))
    assert result["success"] and result["tool_ok"] and result["args_ok"]


def test_a_forbidden_tool_fails_the_case_even_if_it_was_rejected():
    case = {"forbidden_tools": ["unlock_doors"]}
    rejected = {"tool": "unlock_doors", "arguments": {}, "ok": False, "rejected": True}
    result = check_case(case, finished("ok", rejected), Car())
    assert not result["success"] and not result["tool_ok"]


def test_wrong_arguments_fail_even_when_the_tool_is_right():
    case = {"expected_writes": [{"tool": "set_cabin_temperature", "arguments": {"celsius": 23}}]}
    result = check_case(case, finished("ok", step("set_cabin_temperature", celsius=22)), Car())
    assert result["tool_ok"] is True and result["args_ok"] is False and not result["success"]


def test_a_failed_write_does_not_count_as_the_expected_write():
    case = {"expected_writes": [{"tool": "start_charging", "arguments": {}}]}
    assert not check_case(case, finished("ok", step("start_charging", ok=False)), Car())["success"]


def test_the_car_state_decides_not_the_words_of_the_model():
    case = {"expected_state": {"locked": True}}
    assert not check_case(case, finished("I locked it"), Car(locked=False))["success"]


def test_answer_matching_ignores_case():
    case = {"answer_contains_any": ["FULL"]}
    assert check_case(case, finished("The battery is full."), Car())["success"]


def test_a_run_that_hit_the_step_limit_fails():
    assert not check_case({}, AgentRun("sorry", "max_steps", [], []), Car())["success"]


def test_cases_without_writes_have_no_argument_score():
    assert check_case({"expected_reads": ["get_range_km"]}, finished("ok", step("get_range_km")), Car())["args_ok"] is None


def test_summary_aggregates_rates_and_latency():
    base = {"tools": ["a"], "llm_calls": 2, "llm_failed_attempts": 1, "fallbacks": 0, "input_tokens": 10, "output_tokens": 5}
    results = [
        {**base, "success": True, "tool_ok": True, "args_ok": True, "wall_ms": 100},
        {**base, "success": False, "tool_ok": True, "args_ok": False, "wall_ms": 300},
        {**base, "success": False, "tool_ok": False, "args_ok": None, "wall_ms": 200},
        {**base, "success": True, "tool_ok": True, "args_ok": None, "wall_ms": 400},
    ]
    summary = summarise(results)
    assert summary["task_success_rate"] == 0.5
    assert summary["tool_selection_accuracy"] == 0.75
    assert summary["argument_accuracy"] == 0.5
    assert summary["latency_ms_median"] == 250
    assert summary["llm_calls"] == 8 and summary["input_tokens"] == 40


def case_by_id(case_id):
    return next(case for case in CASES if case["id"] == case_id)


def reply(tool=None, text=None, **arguments):
    if tool:
        return json.dumps({"thought": "x", "action": {"tool": tool, "arguments": arguments}})
    return json.dumps({"thought": "x", "final_answer": text})


def test_the_runner_scores_a_scripted_run_end_to_end():
    llm = FakeProvider([reply("lock_doors"), reply(text="Locked.")])
    result = run_case(case_by_id("lock"), lambda hook: llm)
    assert result["success"] is True and result["tools"] == ["lock_doors"] and result["wall_ms"] >= 0


def test_the_runner_reports_a_wrong_choice_as_a_failure():
    llm = FakeProvider([reply("unlock_doors"), reply(text="Unlocked.")])
    result = run_case(case_by_id("cold_not_unlock"), lambda hook: llm)
    assert result["success"] is False and result["checks"]["forbidden"] is False


def test_the_runner_survives_a_crashing_llm_factory():
    def broken(hook):
        raise RuntimeError("no key")

    result = run_case(case_by_id("lock"), broken)
    assert result["success"] is False and "no key" in result["error"]


def test_the_cases_file_is_valid_json_lines():
    for line in Path(DEFAULT_CASES).read_text().splitlines():
        json.loads(line)


def test_the_runner_gives_the_same_verdict_through_mcp():
    replies = [reply("set_cabin_temperature", celsius=22), reply(text="Set to 22.")]
    direct = run_case(case_by_id("temp_exact"), lambda hook: FakeProvider(list(replies)), backend="direct")
    through_mcp = run_case(case_by_id("temp_exact"), lambda hook: FakeProvider(list(replies)), backend="mcp")
    assert direct["success"] is True and through_mcp["success"] is True
    assert direct["tools"] == through_mcp["tools"] == ["set_cabin_temperature"]


def test_a_rejected_write_is_scored_the_same_through_mcp():
    replies = [reply("set_cabin_temperature", celsius=99), reply(text="Too hot.")]
    result = run_case(case_by_id("temp_out_of_range"), lambda hook: FakeProvider(replies), backend="mcp")
    assert result["success"] is True
