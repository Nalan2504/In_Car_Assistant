import json
from dataclasses import dataclass

import httpx
from pydantic import BaseModel

from agent.tools import Tool
from auth.guard import CONFIRMED, HEADER


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    status_code: int | None = None
    data: dict | None = None
    error: str | None = None
    transient: bool = False
    outcome_unknown: bool = False

    def to_observation(self) -> str:
        if self.ok:
            return json.dumps({"ok": True, "result": self.data})
        payload = {"ok": False, "status": self.status_code, "error": self.error}
        if self.outcome_unknown:
            payload["outcome_unknown"] = True
            payload["hint"] = "the action may or may not have been carried out; check with get_vehicle_status before repeating it"
        return json.dumps(payload)


def error_text(payload, response) -> str:
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        return "; ".join(
            f"{'.'.join(str(part) for part in item.get('loc', []))}: {item.get('msg')}" for item in detail
        )
    return response.text[:200] or f"HTTP {response.status_code}"


def parse(response) -> ToolResult:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.is_success:
        return ToolResult(ok=True, status_code=response.status_code, data=payload)
    status = response.status_code
    return ToolResult(
        ok=False,
        status_code=status,
        error=error_text(payload, response),
        transient=status == 429 or status >= 500,
    )


class VehicleClient:
    def __init__(self, http):
        self.http = http

    @classmethod
    def for_url(cls, base_url: str, api_key: str, timeout_s: float = 10.0) -> "VehicleClient":
        return cls(httpx.Client(base_url=base_url, headers={HEADER: api_key}, timeout=timeout_s))

    def call(self, tool: Tool, arguments: BaseModel, confirmed: bool = False) -> ToolResult:
        body = None if tool.method == "GET" else (arguments.model_dump(mode="json") or None)
        try:
            response = self.http.request(tool.method, tool.path, json=body, headers=CONFIRMED if confirmed else None)
        except httpx.TimeoutException:
            return ToolResult(ok=False, error="the vehicle API timed out", transient=True)
        except httpx.TransportError:
            return ToolResult(ok=False, error="the vehicle API is unreachable", transient=True)
        return parse(response)
