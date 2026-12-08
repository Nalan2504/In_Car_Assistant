import asyncio
import json

import httpx
import pytest
from mcp import Client

from agent.executor import ToolExecutor
from agent.mcp_client import CONFIRMED_META
from agent.tools import TOOLS
from agent.vehicle_client import VehicleClient
from mcp_server.server import build_server
from vehicle_api.models import ClimateRequest


def make_server(http):
    return build_server(ToolExecutor(VehicleClient(http), sleep=lambda seconds: None))


def with_client(server, action):
    async def go():
        async with Client(server) as client:
            return await action(client)

    return asyncio.run(go())


def list_tools(server):
    return with_client(server, lambda client: client.list_tools()).tools


def call(server, name, arguments=None, meta=None):
    return with_client(server, lambda client: client.call_tool(name, arguments or {}, meta=meta))


def text_of(result):
    return result.content[0].text


def error_payload(result):
    text = text_of(result)
    return json.loads(text[text.index("{"):])


class FakeHttp:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = 0

    def request(self, method, url, json=None, headers=None):
        self.requests += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_every_vehicle_tool_is_listed_with_the_same_description(client):
    listed = {tool.name: tool for tool in list_tools(make_server(client))}
    assert set(listed) == set(TOOLS)
    for name, tool in TOOLS.items():
        assert listed[name].description == tool.description


def test_input_schema_comes_from_the_same_model_as_the_api(client):
    listed = {tool.name: tool for tool in list_tools(make_server(client))}
    schema = listed["set_cabin_temperature"].input_schema["properties"]["celsius"]
    expected = ClimateRequest.model_json_schema()["properties"]["celsius"]
    assert (schema["minimum"], schema["maximum"]) == (expected["minimum"], expected["maximum"]) == (16, 28)
    assert listed["set_cabin_temperature"].input_schema["required"] == ["celsius"]
    assert listed["get_battery_level"].input_schema["properties"] == {}


def test_only_reading_tools_are_marked_read_only(client):
    for tool in list_tools(make_server(client)):
        assert tool.annotations.read_only_hint is (not TOOLS[tool.name].is_write), tool.name


def test_a_read_tool_returns_the_cars_json(client, car):
    car.battery_percent = 50
    result = call(make_server(client), "get_range_km")
    assert result.is_error is False
    assert json.loads(text_of(result)) == {"range_km": 200.0}


def test_a_write_tool_changes_the_car(client, car):
    result = call(make_server(client), "set_cabin_temperature", {"celsius": 25})
    assert result.is_error is False
    assert json.loads(text_of(result))["cabin_temp_celsius"] == 25
    assert car.cabin_temp_celsius == 25


def test_out_of_range_arguments_are_rejected_before_the_car(client, car):
    result = call(make_server(client), "set_cabin_temperature", {"celsius": 99})
    assert result.is_error is True
    assert "celsius" in text_of(result)
    assert car.cabin_temp_celsius == 21.0


def test_a_missing_argument_is_an_error_result(client):
    assert call(make_server(client), "set_cabin_temperature", {}).is_error is True


def test_an_unknown_tool_is_an_error_result_not_a_crash(client):
    assert call(make_server(client), "open_trunk").is_error is True


def test_an_api_conflict_is_an_error_with_the_status_in_the_message(client, car):
    car.battery_percent = 100
    result = call(make_server(client), "start_charging", meta={CONFIRMED_META: True})
    assert result.is_error is True
    payload = error_payload(result)
    assert (payload["status"], payload["error"]) == (409, "battery is already full")
    assert car.is_charging is False


def test_a_timed_out_write_reaches_the_api_once_and_is_marked_unknown():
    http = FakeHttp(httpx.ReadTimeout("slow"), httpx.Response(200, json={}))
    result = call(make_server(http), "unlock_doors")
    assert http.requests == 1
    assert result.is_error is True
    assert error_payload(result)["outcome_unknown"] is True


def test_a_read_survives_a_transient_failure_through_mcp():
    http = FakeHttp(httpx.Response(503, json={"detail": "busy"}), httpx.Response(200, json={"battery_percent": 80}))
    result = call(make_server(http), "get_battery_level")
    assert result.is_error is False and http.requests == 2
