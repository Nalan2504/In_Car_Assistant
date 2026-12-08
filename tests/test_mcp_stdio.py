import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from mcp import StdioServerParameters

from agent.executor import ToolExecutor
from agent.mcp_client import McpVehicleClient
from agent.tools import validate_call
from auth.keys import KeyRing, get_key_ring
from tests.conftest import READ_KEY, WRITE_KEY
from vehicle_api.main import app, get_car
from vehicle_api.state import Car

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def live_api(monkeypatch):
    car = Car()
    key_ring = KeyRing(READ_KEY, WRITE_KEY)
    monkeypatch.setattr("vehicle_api.main.get_key_ring", lambda: key_ring)
    app.dependency_overrides[get_car] = lambda: car
    app.dependency_overrides[get_key_ring] = lambda: key_ring
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}", car
    server.should_exit = True
    thread.join(timeout=5)
    app.dependency_overrides.clear()


def stdio_server(url: str, api_key: str = WRITE_KEY) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env={"VEHICLE_API_URL": url, "VEHICLE_API_KEY": api_key, "PYTHONPATH": str(ROOT)},
        cwd=ROOT,
    )


def run(executor, name, arguments=None):
    tool, parsed = validate_call(name, arguments)
    return executor.run(tool, parsed, confirmed=tool.needs_confirmation)


def test_a_separate_server_process_controls_the_car_over_stdio(live_api):
    url, car = live_api
    with McpVehicleClient(stdio_server(url), timeout_s=30) as mcp:
        executor = ToolExecutor(mcp)
        assert run(executor, "get_range_km").data == {"range_km": 320.0}
        assert run(executor, "set_cabin_temperature", {"celsius": 24}).ok
        assert run(executor, "unlock_doors").ok
        conflict = run(executor, "start_charging")
        assert conflict.ok and car.is_charging is True
    assert car.cabin_temp_celsius == 24 and car.locked is False


def test_rejections_cross_the_process_boundary_with_their_status(live_api):
    url, car = live_api
    car.battery_percent = 100
    with McpVehicleClient(stdio_server(url), timeout_s=30) as mcp:
        result = run(ToolExecutor(mcp), "start_charging")
    assert (result.ok, result.status_code, result.error) == (False, 409, "battery is already full")


def test_an_mcp_server_with_the_read_key_can_look_but_not_touch(live_api):
    url, car = live_api
    with McpVehicleClient(stdio_server(url, READ_KEY), timeout_s=30) as mcp:
        executor = ToolExecutor(mcp)
        assert run(executor, "get_range_km").ok
        result = run(executor, "unlock_doors")
    assert (result.ok, result.status_code) == (False, 403)
    assert car.locked is True


def test_an_unreachable_api_gives_a_clear_failure_not_a_hang():
    with McpVehicleClient(stdio_server(f"http://127.0.0.1:{free_port()}"), timeout_s=30) as mcp:
        executor = ToolExecutor(mcp, sleep=lambda seconds: None)
        result = run(executor, "get_battery_level")
    assert result.ok is False
    assert "unreachable" in result.error or "timed out" in result.error
