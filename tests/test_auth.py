import stat

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from agent.executor import ToolExecutor
from agent.tools import TOOLS, validate_call
from agent.vehicle_client import VehicleClient
from auth.create_keys import add_missing_keys
from auth.guard import CONFIRMED, HEADER
from auth.keys import READ_VAR, WRITE_VAR, KeyRing
from tests.conftest import READ_KEY, WRITE_KEY
from vehicle_api.main import app

ROUTES = [(tool.method, tool.path) for tool in TOOLS.values()]
WRITES = [(method, path) for method, path in ROUTES if method != "GET"]
READS = [(method, path) for method, path in ROUTES if method == "GET"]


@pytest.fixture
def stranger(client):
    return TestClient(app)


@pytest.fixture
def reader(client):
    return TestClient(app, headers={HEADER: READ_KEY})


@pytest.mark.parametrize("method, path", ROUTES)
@pytest.mark.parametrize("headers", [{}, {HEADER: ""}, {HEADER: "wrong"}, {HEADER: WRITE_KEY + "x"}, {HEADER: WRITE_KEY[:-1]}])
def test_every_endpoint_rejects_a_missing_or_wrong_key(stranger, car, method, path, headers):
    before = dict(vars(car))
    response = stranger.request(method, path, headers=headers)
    assert response.status_code == 401
    assert vars(car) == before


@pytest.mark.parametrize("method, path", READS)
def test_the_read_key_can_read(reader, method, path):
    assert reader.request(method, path).status_code == 200


@pytest.mark.parametrize("method, path", WRITES)
def test_the_read_key_cannot_change_anything(reader, car, method, path):
    before = dict(vars(car))
    response = reader.request(method, path)
    assert response.status_code == 403
    assert "write" in response.json()["detail"]
    assert vars(car) == before


def test_the_write_key_can_read_and_write(client, car):
    assert client.get("/vehicle").status_code == 200
    assert client.post("/vehicle/doors/unlock", headers=CONFIRMED).status_code == 200
    assert car.locked is False


def test_a_key_in_the_url_is_not_accepted(stranger):
    assert stranger.get("/vehicle", params={HEADER: WRITE_KEY}).status_code == 401


def test_a_non_ascii_key_is_rejected_not_crashed(stranger):
    assert stranger.get("/vehicle", headers={HEADER: "schlüssel".encode()}).status_code == 401


def test_the_key_is_checked_before_the_request_body(stranger):
    assert stranger.put("/vehicle/climate", json={"celsius": 99}).status_code == 401


@pytest.mark.parametrize("read_key, write_key, message", [
    ("", WRITE_KEY, READ_VAR),
    (READ_KEY, "", WRITE_VAR),
    (READ_KEY, "short", WRITE_VAR),
    (READ_KEY, READ_KEY, "different"),
])
def test_unsafe_key_settings_are_refused_without_showing_the_keys(read_key, write_key, message):
    with pytest.raises(ValueError, match=message) as error:
        KeyRing(read_key, write_key)
    assert READ_KEY not in str(error.value) and WRITE_KEY not in str(error.value)


def test_the_api_does_not_start_without_keys(monkeypatch):
    def no_keys():
        return KeyRing("", "")

    monkeypatch.setattr("vehicle_api.main.get_key_ring", no_keys)
    with pytest.raises(ValueError, match="create_keys"):
        with TestClient(app):
            pass


def test_the_vehicle_client_sends_its_key_in_the_header():
    vehicle = VehicleClient.for_url("http://car", api_key=WRITE_KEY)
    assert vehicle.http.headers[HEADER] == WRITE_KEY


def test_a_rejected_agent_gets_a_clear_error_without_retries_or_the_key(reader):
    sleeps = []
    result = ToolExecutor(VehicleClient(reader), sleep=sleeps.append).run(*validate_call("unlock_doors", {}))
    assert (result.ok, result.status_code, result.outcome_unknown) == (False, 403, False)
    assert sleeps == [] and READ_KEY not in result.to_observation()


def test_create_keys_adds_two_working_keys_and_keeps_the_rest(tmp_path):
    path = tmp_path / ".env"
    path.write_text("OTHER=keep-me")
    assert add_missing_keys(path) == [READ_VAR, WRITE_VAR]
    values = dotenv_values(path)
    assert values["OTHER"] == "keep-me"
    assert KeyRing(values[READ_VAR], values[WRITE_VAR]).scopes_for(values[READ_VAR]) == {"read"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_create_keys_never_replaces_existing_keys(tmp_path):
    path = tmp_path / ".env"
    add_missing_keys(path)
    before = path.read_text()
    assert add_missing_keys(path) == []
    assert path.read_text() == before


def test_health_is_the_only_route_without_a_key(stranger):
    open_paths = set(app.openapi()["paths"]) - {path for _, path in ROUTES}
    assert open_paths == {"/health"}
    response = stranger.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})
