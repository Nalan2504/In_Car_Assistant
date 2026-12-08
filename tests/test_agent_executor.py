import json

import httpx
import pytest

from agent.executor import ToolExecutor
from agent.tools import validate_call
from agent.vehicle_client import ToolResult, VehicleClient


class ScriptedVehicle:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def call(self, tool, arguments, confirmed=False):
        self.calls += 1
        return self.results.pop(0)


OK = ToolResult(ok=True, status_code=200, data={"battery_percent": 80})
BUSY = ToolResult(ok=False, status_code=503, error="busy", transient=True)
CONFLICT = ToolResult(ok=False, status_code=409, error="battery is already full")


def run(name, results, **kwargs):
    sleeps = []
    vehicle = ScriptedVehicle(results)
    executor = ToolExecutor(vehicle, sleep=sleeps.append, **kwargs)
    tool, arguments = validate_call(name, None)
    return executor.run(tool, arguments), vehicle, sleeps


def test_a_read_is_retried_until_it_succeeds_with_doubling_waits():
    result, vehicle, sleeps = run("get_battery_level", [BUSY, BUSY, OK], base_delay_s=0.5)
    assert result.ok and vehicle.calls == 3
    assert sleeps == [0.5, 1.0]


def test_a_read_gives_up_after_the_attempt_budget():
    result, vehicle, sleeps = run("get_battery_level", [BUSY, BUSY, BUSY], max_read_attempts=3)
    assert not result.ok and result.transient and vehicle.calls == 3
    assert len(sleeps) == 2


def test_a_permanent_read_failure_is_not_retried():
    result, vehicle, sleeps = run("get_battery_level", [CONFLICT])
    assert result.status_code == 409 and vehicle.calls == 1 and sleeps == []


@pytest.mark.parametrize("name", ["unlock_doors", "lock_doors", "start_charging", "stop_charging"])
def test_a_write_is_never_retried_and_the_outcome_is_marked_unknown(name):
    result, vehicle, sleeps = run(name, [BUSY, OK])
    assert vehicle.calls == 1 and sleeps == []
    assert result.outcome_unknown is True


def test_a_successful_write_is_returned_untouched():
    result, _, _ = run("lock_doors", [OK])
    assert result.ok and result.outcome_unknown is False


def test_a_rejected_write_is_a_clear_answer_not_an_unknown_outcome():
    result, _, _ = run("start_charging", [CONFLICT])
    assert result.status_code == 409 and result.outcome_unknown is False


def test_the_observation_tells_the_model_to_check_before_repeating():
    result, _, _ = run("unlock_doors", [BUSY])
    observation = json.loads(result.to_observation())
    assert observation["outcome_unknown"] is True
    assert "get_vehicle_status" in observation["hint"]


class TimingOutHttp:
    def __init__(self):
        self.requests = 0

    def request(self, method, url, json=None, headers=None):
        self.requests += 1
        raise httpx.ReadTimeout("slow")


def test_a_timed_out_unlock_reaches_the_api_exactly_once():
    http = TimingOutHttp()
    executor = ToolExecutor(VehicleClient(http), sleep=lambda seconds: None)
    tool, arguments = validate_call("unlock_doors", None)
    result = executor.run(tool, arguments)
    assert http.requests == 1
    assert result.outcome_unknown is True
