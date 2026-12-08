import re

import pytest

from agent.tools import TOOLS, ToolCallError, describe_tools, validate_call
from vehicle_api.main import app
from vehicle_api.models import ClimateRequest

EXPECTED_NAMES = {
    "get_vehicle_status",
    "get_battery_level",
    "get_range_km",
    "set_cabin_temperature",
    "change_cabin_temperature",
    "lock_doors",
    "unlock_doors",
    "set_navigation_destination",
    "start_charging",
    "stop_charging",
}


def vehicle_routes():
    return {
        (method, route.path)
        for route in app.routes
        if hasattr(route, "methods") and route.path.startswith("/vehicle")
        for method in route.methods
    }


def test_the_ten_expected_tools_exist():
    assert set(TOOLS) == EXPECTED_NAMES


def test_every_tool_maps_to_a_real_api_route():
    routes = vehicle_routes()
    for tool in TOOLS.values():
        assert (tool.method, tool.path) in routes, tool.name


def test_every_api_route_has_a_tool():
    assert vehicle_routes() == {(tool.method, tool.path) for tool in TOOLS.values()}


def test_only_reads_are_not_writes():
    writes = {name for name, tool in TOOLS.items() if tool.is_write}
    assert writes == {
        "set_cabin_temperature",
        "change_cabin_temperature",
        "lock_doors",
        "unlock_doors",
        "set_navigation_destination",
        "start_charging",
        "stop_charging",
    }


def test_names_are_snake_case_and_descriptions_are_not_empty():
    for name, tool in TOOLS.items():
        assert tool.name == name
        assert re.fullmatch(r"[a-z]+(_[a-z]+)*", name)
        assert len(tool.description) > 20


def test_temperature_tool_states_its_unit_and_range():
    description = TOOLS["set_cabin_temperature"].description
    assert "°C" in description and "16" in description and "28" in description


def test_valid_arguments_are_parsed_into_the_argument_model():
    tool, arguments = validate_call("set_cabin_temperature", {"celsius": 22})
    assert tool.name == "set_cabin_temperature"
    assert arguments == ClimateRequest(celsius=22)


@pytest.mark.parametrize("celsius", [16, 28])
def test_temperature_boundaries_are_accepted(celsius):
    assert validate_call("set_cabin_temperature", {"celsius": celsius})[1].celsius == celsius


@pytest.mark.parametrize("celsius", [15.9, 28.1, 99, "warm"])
def test_bad_temperatures_are_rejected_with_the_field_name(celsius):
    with pytest.raises(ToolCallError, match="celsius"):
        validate_call("set_cabin_temperature", {"celsius": celsius})


def test_missing_required_argument_is_rejected():
    with pytest.raises(ToolCallError, match="celsius"):
        validate_call("set_cabin_temperature", {})


@pytest.mark.parametrize("address", ["", "a" * 201])
def test_bad_navigation_addresses_are_rejected(address):
    with pytest.raises(ToolCallError, match="address"):
        validate_call("set_navigation_destination", {"address": address})


@pytest.mark.parametrize("arguments", [None, {}])
def test_tools_without_arguments_accept_none_or_empty(arguments):
    assert validate_call("lock_doors", arguments)[0].name == "lock_doors"


def test_tools_without_arguments_reject_invented_arguments():
    with pytest.raises(ToolCallError, match="lock_doors"):
        validate_call("lock_doors", {"force": True})


def test_unknown_tool_error_lists_the_valid_names():
    with pytest.raises(ToolCallError) as error:
        validate_call("open_trunk", {})
    message = str(error.value)
    assert "open_trunk" in message
    assert all(name in message for name in EXPECTED_NAMES)


def test_describe_tools_mentions_every_tool_and_the_argument_schema():
    text = describe_tools()
    assert all(name in text for name in EXPECTED_NAMES)
    assert '"celsius"' in text and '"address"' in text


def test_unlock_description_steers_comfort_requests_to_the_temperature_tool():
    description = TOOLS["unlock_doors"].description
    assert "ONLY" in description and "Do NOT" in description
    assert "set_cabin_temperature" in description
    assert "confirmation" in description


def test_temperature_descriptions_separate_exact_and_relative_requests():
    exact = TOOLS["set_cabin_temperature"].description
    relative = TOOLS["change_cabin_temperature"].description
    assert "change_cabin_temperature" in exact and "Fahrenheit" in exact
    assert "ask" in relative and "16 to 28" in relative


@pytest.mark.parametrize("by_degrees", [-12.1, 12.1, "a bit", float("nan")])
def test_bad_temperature_changes_are_rejected(by_degrees):
    with pytest.raises(ToolCallError, match="by_degrees"):
        validate_call("change_cabin_temperature", {"by_degrees": by_degrees})


def test_every_tool_named_in_a_description_exists():
    for tool in TOOLS.values():
        for mentioned in re.findall(r"\b(?:get|set|change|start|stop|lock|unlock)_[a-z_]+\b", tool.description):
            assert mentioned in TOOLS, f"{tool.name} mentions unknown tool {mentioned}"
