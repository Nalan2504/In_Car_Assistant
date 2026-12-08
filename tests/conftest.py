import pytest
from fastapi.testclient import TestClient

from auth.guard import HEADER
from auth.keys import KeyRing, get_key_ring
from vehicle_api.main import app, get_car
from vehicle_api.state import Car

READ_KEY = "test-read-key-" + "r" * 32
WRITE_KEY = "test-write-key-" + "w" * 32


@pytest.fixture
def car():
    return Car()


@pytest.fixture
def client(car):
    app.dependency_overrides[get_car] = lambda: car
    app.dependency_overrides[get_key_ring] = lambda: KeyRing(READ_KEY, WRITE_KEY)
    yield TestClient(app, headers={HEADER: WRITE_KEY})
    app.dependency_overrides.clear()
