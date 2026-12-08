import inspect
import json
import os
from typing import Annotated

from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from agent.executor import ToolExecutor
from agent.mcp_client import CONFIRMED_META
from agent.tools import TOOLS, Tool
from agent.vehicle_client import VehicleClient
from auth.keys import WRITE_VAR

DEFAULT_API_URL = "http://127.0.0.1:8000"
INSTRUCTIONS = "Tools for reading and controlling one vehicle. Writes change the car; read the status before repeating a write."


def tool_function(tool: Tool, executor: ToolExecutor):
    parameters = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=Annotated[field.annotation, field])
        for name, field in tool.arguments.model_fields.items()
    ]
    parameters.append(inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context))

    def run(ctx: Context, **kwargs):
        confirmed = (ctx.request_context.meta or {}).get(CONFIRMED_META) is True
        result = executor.run(tool, tool.arguments.model_validate(kwargs), confirmed=confirmed)
        if not result.ok:
            raise ToolError(result.to_observation())
        return json.dumps(result.data)

    run.__signature__ = inspect.Signature(parameters)
    run.__name__ = tool.name
    return run


def build_server(executor: ToolExecutor) -> MCPServer:
    server = MCPServer("car-assistant-vehicle", instructions=INSTRUCTIONS)
    for tool in TOOLS.values():
        server.add_tool(
            tool_function(tool, executor),
            name=tool.name,
            description=tool.description,
            annotations=ToolAnnotations(readOnlyHint=not tool.is_write, openWorldHint=False),
        )
    return server


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("VEHICLE_API_KEY") or os.environ.get(WRITE_VAR, "")
    vehicle = VehicleClient.for_url(os.environ.get("VEHICLE_API_URL", DEFAULT_API_URL), api_key)
    build_server(ToolExecutor(vehicle)).run("stdio")


if __name__ == "__main__":
    main()
