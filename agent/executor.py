import time
from dataclasses import replace
from typing import Callable

from pydantic import BaseModel

from agent.tools import Tool
from agent.vehicle_client import ToolResult


class ToolExecutor:
    def __init__(self, vehicle, max_read_attempts: int = 3, base_delay_s: float = 0.5,
                 sleep: Callable[[float], None] = time.sleep):
        self.vehicle = vehicle
        self.max_read_attempts = max_read_attempts
        self.base_delay_s = base_delay_s
        self.sleep = sleep

    def run(self, tool: Tool, arguments: BaseModel, confirmed: bool = False) -> ToolResult:
        if tool.is_write:
            result = self.vehicle.call(tool, arguments, confirmed=confirmed)
            return replace(result, outcome_unknown=True) if result.transient else result
        for attempt in range(1, self.max_read_attempts + 1):
            result = self.vehicle.call(tool, arguments)
            if result.ok or not result.transient or attempt == self.max_read_attempts:
                return result
            self.sleep(self.base_delay_s * 2 ** (attempt - 1))
        return result
