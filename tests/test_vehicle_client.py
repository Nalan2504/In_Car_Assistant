import json

import httpx
import pytest

from agent.tools import validate_call
from agent.vehicle_client import ToolResult, VehicleClient
from vehicle_api.models import ClimateRequest


class FakeHttp:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def request(self, method, url, json=None, headers=None):
        self.requests.append((method, url, json))
        if self.error:
            raise self.error
        return self.response


def run(vehicle, name, arguments=None):
    tool, parsed = validate_call(name, arguments)
    return vehicle.call(tool, parsed, confirmed=tool.needs_confirmation)


def test_get_tool_returns_the_status(client):
    result = run(VehicleClient(client), "get_vehicle_status")
    assert result.ok and result.status_code == 200
    assert result.data["battery_percent"] == 80


def test_read_tools_return_their_own_shape(client, car):
    car.battery_percent = 50
    vehicle = VehicleClient(client)
    assert run(vehicle, "get_battery_level").data == {"battery_percent": 50}
    assert run(vehicle, "get_range_km").data == {"range_km": 200.0}


def test_set_temperature_sends_the_body_and_changes_the_car(client, car):
    result = run(VehicleClient(client), "set_cabin_temperature", {"celsius": 25})
    assert result.ok
    assert result.data["cabin_temp_celsius"] == 25
    assert car.cabin_temp_celsius == 25


def test_lock_and_unlock_work_without_a_body(client, car):
    vehicle = VehicleClient(client)
    assert run(vehicle, "unlock_doors").ok and car.locked is False
    assert run(vehicle, "lock_doors").ok and car.locked is True


def test_navigation_sends_the_address(client, car):
    result = run(VehicleClient(client), "set_navigation_destination", {"address": "Petuelring 130, Munich"})
    assert result.ok
    assert car.destination == "Petuelring 130, Munich"


def test_conflict_is_reported_as_a_permanent_failure(client, car):
    car.battery_percent = 100
    result = run(VehicleClient(client), "start_charging")
    assert (result.ok, result.status_code) == (False, 409)
    assert result.error == "battery is already full"
    assert result.transient is False
    assert car.is_charging is False


def test_api_validation_error_names_the_field(client, car):
    tool, _ = validate_call("set_cabin_temperature", {"celsius": 22})
    result = VehicleClient(client).call(tool, ClimateRequest.model_construct(celsius=99))
    assert (result.ok, result.status_code) == (False, 422)
    assert "celsius" in result.error
    assert result.transient is False
    assert car.cabin_temp_celsius == 21.0


def test_get_requests_send_no_body_and_post_without_arguments_sends_none():
    fake = FakeHttp(httpx.Response(200, json={"ok": 1}))
    vehicle = VehicleClient(fake)
    run(vehicle, "get_battery_level")
    run(vehicle, "lock_doors")
    assert fake.requests == [("GET", "/vehicle/battery", None), ("POST", "/vehicle/doors/lock", None)]


def test_requests_with_arguments_send_json():
    fake = FakeHttp(httpx.Response(200, json={}))
    run(VehicleClient(fake), "set_cabin_temperature", {"celsius": 22})
    assert fake.requests == [("PUT", "/vehicle/climate", {"celsius": 22.0})]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_rate_limits_and_server_errors_are_transient(status):
    fake = FakeHttp(httpx.Response(status, json={"detail": "busy"}))
    result = run(VehicleClient(fake), "get_battery_level")
    assert (result.ok, result.status_code, result.transient) == (False, status, True)


@pytest.mark.parametrize("error, text", [
    (httpx.ReadTimeout("slow"), "timed out"),
    (httpx.ConnectError("refused"), "unreachable"),
])
def test_network_failures_are_transient_and_have_no_status(error, text):
    result = run(VehicleClient(FakeHttp(error=error)), "get_battery_level")
    assert (result.ok, result.status_code, result.transient) == (False, None, True)
    assert text in result.error


def test_non_json_error_body_does_not_crash():
    fake = FakeHttp(httpx.Response(502, content=b"<html>Bad gateway</html>"))
    result = run(VehicleClient(fake), "get_battery_level")
    assert result.status_code == 502
    assert "Bad gateway" in result.error


def test_observations_are_json_the_model_can_read():
    good = json.loads(ToolResult(ok=True, status_code=200, data={"battery_percent": 80}).to_observation())
    bad = json.loads(ToolResult(ok=False, status_code=409, error="battery is already full").to_observation())
    assert good == {"ok": True, "result": {"battery_percent": 80}}
    assert bad == {"ok": False, "status": 409, "error": "battery is already full"}
