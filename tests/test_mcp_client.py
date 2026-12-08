import json
import sys
from pathlib import Path

import httpx
import pytest
from mcp import StdioServerParameters

from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.mcp_client import McpVehicleClient, error_payload, to_tool_result
from agent.tools import validate_call
from agent.vehicle_client import VehicleClient
from llm.fake import FakeProvider
from mcp_server.server import build_server
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def block(text):
    return SimpleNamespace(type="text", text=text)


def server_for(http):
    return build_server(ToolExecutor(VehicleClient(http), sleep=lambda seconds: None))


def run(mcp, name, arguments=None):
    tool, parsed = validate_call(name, arguments)
    return mcp.call(tool, parsed, confirmed=tool.needs_confirmation)


def test_error_payload_is_found_after_the_sdk_prefix():
    text = 'Error executing tool x: {"ok": false, "status": 409, "error": "full"}'
    assert error_payload(text) == {"ok": False, "status": 409, "error": "full"}


def test_error_payload_of_plain_text_is_none():
    assert error_payload("Unknown tool: open_trunk") is None
    assert error_payload("broken {not json") is None


def test_successful_results_become_ok_tool_results():
    result = to_tool_result(SimpleNamespace(is_error=False, content=[block('{"battery_percent": 80}')]))
    assert result.ok and result.data == {"battery_percent": 80}


def test_error_results_keep_status_message_and_unknown_outcome():
    text = 'Error executing tool x: {"ok": false, "status": null, "error": "timed out", "outcome_unknown": true}'
    result = to_tool_result(SimpleNamespace(is_error=True, content=[block(text)]))
    assert (result.ok, result.error, result.outcome_unknown) == (False, "timed out", True)
    assert result.transient is False


def test_plain_text_errors_are_kept_as_the_message():
    result = to_tool_result(SimpleNamespace(is_error=True, content=[block("Unknown tool: open_trunk")]))
    assert result.ok is False and "Unknown tool" in result.error


def test_a_read_through_mcp_returns_the_status(client):
    with McpVehicleClient(server_for(client)) as mcp:
        result = run(mcp, "get_vehicle_status")
    assert result.ok and result.data["battery_percent"] == 80


def test_a_write_through_mcp_changes_the_car(client, car):
    with McpVehicleClient(server_for(client)) as mcp:
        assert run(mcp, "lock_doors").ok
        assert run(mcp, "unlock_doors").ok
    assert car.locked is False


def test_an_api_conflict_survives_the_round_trip(client, car):
    car.battery_percent = 100
    with McpVehicleClient(server_for(client)) as mcp:
        result = run(mcp, "start_charging")
    assert (result.ok, result.status_code, result.error) == (False, 409, "battery is already full")


def test_a_write_timeout_keeps_its_unknown_outcome_without_extra_retries():
    class Http:
        requests = 0

        def request(self, method, url, json=None, headers=None):
            Http.requests += 1
            raise httpx.ReadTimeout("slow")

    with McpVehicleClient(server_for(Http())) as mcp:
        result = ToolExecutor(mcp, sleep=lambda seconds: None).run(*validate_call("unlock_doors", None))
    assert Http.requests == 1
    assert result.outcome_unknown is True


def test_the_agent_works_through_mcp_with_no_changes(client, car):
    replies = [
        json.dumps({"thought": "x", "action": {"tool": "set_cabin_temperature", "arguments": {"celsius": 23}}}),
        json.dumps({"thought": "x", "final_answer": "Set to 23 degrees."}),
    ]
    with McpVehicleClient(server_for(client)) as mcp:
        run_result = Agent(FakeProvider(replies), ToolExecutor(mcp)).run("Make it 23 degrees")
    assert run_result.stop_reason == "final" and run_result.steps[0]["ok"] is True
    assert car.cabin_temp_celsius == 23


def test_close_can_be_called_after_use(client):
    mcp = McpVehicleClient(server_for(client))
    run(mcp, "get_battery_level")
    mcp.close()
    assert not mcp.thread.is_alive()
