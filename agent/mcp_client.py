import asyncio
import json
import threading

from mcp import Client
from pydantic import BaseModel

from agent.tools import Tool
from agent.vehicle_client import ToolResult

CONFIRMED_META = "car-assistant/user-confirmed"


def error_payload(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    try:
        payload = json.loads(text[start:])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def to_tool_result(result) -> ToolResult:
    text = "".join(block.text for block in result.content if getattr(block, "type", "") == "text")
    if not result.is_error:
        try:
            data = json.loads(text)
        except ValueError:
            data = {"text": text}
        return ToolResult(ok=True, status_code=200, data=data)
    payload = error_payload(text)
    if payload is None:
        return ToolResult(ok=False, error=text[:300])
    return ToolResult(
        ok=False,
        status_code=payload.get("status"),
        error=payload.get("error"),
        outcome_unknown=bool(payload.get("outcome_unknown")),
    )


class McpVehicleClient:
    def __init__(self, server, timeout_s: float = 30.0):
        self.timeout_s = timeout_s
        self.client = Client(server)
        self.ready = threading.Event()
        self.failure: Exception | None = None
        self.stop: asyncio.Event | None = None
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.main = asyncio.run_coroutine_threadsafe(self.serve(), self.loop)
        if not self.ready.wait(timeout_s) or self.failure is not None:
            self.shutdown_loop()
            raise ConnectionError(f"could not connect to the MCP server: {self.failure!r}")

    async def serve(self) -> None:
        self.stop = asyncio.Event()
        try:
            async with self.client:
                self.ready.set()
                await self.stop.wait()
        except Exception as error:
            self.failure = error
        finally:
            self.ready.set()

    def run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(self.timeout_s)

    def call(self, tool: Tool, arguments: BaseModel, confirmed: bool = False) -> ToolResult:
        meta = {CONFIRMED_META: True} if confirmed else None
        try:
            result = self.run(self.client.call_tool(tool.name, arguments.model_dump(mode="json"), meta=meta))
        except TimeoutError:
            return ToolResult(ok=False, error="the MCP server timed out", transient=True)
        except Exception as error:
            return ToolResult(ok=False, error=f"MCP connection problem: {type(error).__name__}", transient=True)
        return to_tool_result(result)

    def shutdown_loop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)

    def close(self) -> None:
        if self.stop is not None:
            self.loop.call_soon_threadsafe(self.stop.set)
            try:
                self.main.result(self.timeout_s)
            except Exception:
                pass
        self.shutdown_loop()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
