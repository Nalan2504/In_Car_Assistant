import pytest
from fastapi.testclient import TestClient

from vehicle_api.main import app, get_car
from vehicle_api.state import Car


@pytest.fixture
def car():
    return Car()


@pytest.fixture
def client(car):
    app.dependency_overrides[get_car] = lambda: car
    yield TestClient(app)
    app.dependency_overrides.clear()
