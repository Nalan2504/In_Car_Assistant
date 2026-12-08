import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from vehicle_api.models import ClimateChangeRequest, ClimateRequest, NavigationRequest


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallError(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[BaseModel]
    method: Literal["GET", "POST", "PUT"]
    path: str
    confirm_question: str | None = None

    @property
    def needs_confirmation(self) -> bool:
        return self.confirm_question is not None

    @property
    def is_write(self) -> bool:
        return self.method != "GET"


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in [
        Tool(
            name="get_vehicle_status",
            description=(
                "Read the full vehicle status: battery percent, remaining range in km, whether the doors are "
                "locked, cabin temperature in °C, navigation destination and whether it is charging. "
                "Use it for general questions about the car. Does not change anything."
            ),
            arguments=NoArguments,
            method="GET",
            path="/vehicle",
        ),
        Tool(
            name="get_battery_level",
            description="Read the battery charge as a percentage from 0 to 100. Does not change anything.",
            arguments=NoArguments,
            method="GET",
            path="/vehicle/battery",
        ),
        Tool(
            name="get_range_km",
            description=(
                "Read the remaining driving range in kilometres. Use it to judge whether a trip distance "
                "can be reached. Does not change anything."
            ),
            arguments=NoArguments,
            method="GET",
            path="/vehicle/range",
        ),
        Tool(
            name="set_cabin_temperature",
            description=(
                "Set the target cabin temperature to an absolute value in °C, from 16 to 28 (one point = 1 °C). "
                "Use it only when the user names the temperature they want, such as 'set it to 22'. "
                "For 'warmer' or 'colder' use change_cabin_temperature. "
                "Never use Fahrenheit: convert it first. Changes the car."
            ),
            arguments=ClimateRequest,
            method="PUT",
            path="/vehicle/climate",
        ),
        Tool(
            name="change_cabin_temperature",
            description=(
                "Make the cabin warmer or colder by a number of degrees (°C) from its current temperature. "
                "'2 degrees warmer' is by_degrees 2, '3 degrees colder' is by_degrees -3. The car does the sum. "
                "If the user did not say by how many degrees, ask them first. "
                "Fails if the result would be outside 16 to 28. Changes the car."
            ),
            arguments=ClimateChangeRequest,
            method="POST",
            path="/vehicle/climate/change",
        ),
        Tool(
            name="lock_doors",
            description="Lock all doors. Safe to call when the doors are already locked. Changes the car.",
            arguments=NoArguments,
            method="POST",
            path="/vehicle/doors/lock",
        ),
        Tool(
            name="unlock_doors",
            description=(
                "Unlock all vehicle doors. Use ONLY when the user explicitly asks to unlock the car or let "
                "someone in. Do NOT use it for temperature, comfort or weather requests such as \"I'm cold\" "
                "(use set_cabin_temperature instead). Safety-critical: the app asks the user for "
                "confirmation before it runs. Changes the car."
            ),
            arguments=NoArguments,
            method="POST",
            path="/vehicle/doors/unlock",
            confirm_question="Do you want me to unlock all doors?",
        ),
        Tool(
            name="set_navigation_destination",
            description=(
                "Set the navigation destination to a street address or place name (1 to 200 characters). "
                "Replaces any current destination. Changes the car."
            ),
            arguments=NavigationRequest,
            method="PUT",
            path="/vehicle/navigation",
        ),
        Tool(
            name="start_charging",
            description=(
                "Start charging the battery. Fails if the battery is already 100% full. "
                "To check whether the car is charging, use get_vehicle_status instead. Changes the car."
            ),
            arguments=NoArguments,
            method="POST",
            path="/vehicle/charging/start",
            confirm_question="Do you want me to start charging?",
        ),
        Tool(
            name="stop_charging",
            description="Stop charging the battery. Safe to call when the car is not charging. Changes the car.",
            arguments=NoArguments,
            method="POST",
            path="/vehicle/charging/stop",
            confirm_question="Do you want me to stop charging?",
        ),
    ]
}


def summarise(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'arguments'}: {item['msg']}"
        for item in error.errors()
    )


def validate_call(name: str, arguments: dict | None) -> tuple[Tool, BaseModel]:
    tool = TOOLS.get(name)
    if tool is None:
        raise ToolCallError(f"unknown tool {name!r}; available tools: {', '.join(sorted(TOOLS))}")
    try:
        return tool, tool.arguments.model_validate(arguments or {})
    except ValidationError as error:
        raise ToolCallError(f"invalid arguments for {name}: {summarise(error)}") from error


def describe_tools() -> str:
    lines = []
    for tool in TOOLS.values():
        properties = tool.arguments.model_json_schema().get("properties", {})
        lines.append(f"- {tool.name}: {tool.description}\n  arguments: {json.dumps(properties)}")
    return "\n".join(lines)
