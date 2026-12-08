import pytest

from auth.guard import CONFIRMED


def test_set_climate_updates_temperature(client, car):
    response = client.put("/vehicle/climate", json={"celsius": 23.5})
    assert response.status_code == 200
    assert response.json()["cabin_temp_celsius"] == 23.5
    assert car.cabin_temp_celsius == 23.5


@pytest.mark.parametrize("celsius", [16, 28])
def test_set_climate_accepts_the_boundaries(client, celsius):
    response = client.put("/vehicle/climate", json={"celsius": celsius})
    assert response.status_code == 200
    assert response.json()["cabin_temp_celsius"] == celsius


@pytest.mark.parametrize("celsius", [15.9, 28.1, 99, "warm"])
def test_set_climate_rejects_bad_values_in_the_body(client, car, celsius):
    response = client.put("/vehicle/climate", json={"celsius": celsius})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "celsius"]
    assert car.cabin_temp_celsius == 21.0


def test_set_climate_rejects_missing_field(client):
    response = client.put("/vehicle/climate", json={})
    assert response.status_code == 422


def test_lock_doors_locks_an_unlocked_car(client, car):
    car.locked = False
    response = client.post("/vehicle/doors/lock")
    assert response.status_code == 200
    assert response.json()["locked"] is True


def test_lock_doors_is_idempotent(client):
    first = client.post("/vehicle/doors/lock")
    second = client.post("/vehicle/doors/lock")
    assert first.status_code == second.status_code == 200
    assert second.json()["locked"] is True


def test_unlock_doors_unlocks_a_locked_car(client, car):
    assert car.locked is True
    response = client.post("/vehicle/doors/unlock", headers=CONFIRMED)
    assert response.status_code == 200
    assert response.json()["locked"] is False
    assert car.locked is False


def test_set_navigation_stores_destination(client, car):
    response = client.put("/vehicle/navigation", json={"address": "Petuelring 130, Munich"})
    assert response.status_code == 200
    assert response.json()["destination"] == "Petuelring 130, Munich"
    assert car.destination == "Petuelring 130, Munich"


def test_set_navigation_accepts_200_characters(client):
    response = client.put("/vehicle/navigation", json={"address": "a" * 200})
    assert response.status_code == 200


@pytest.mark.parametrize("address", ["", "a" * 201])
def test_set_navigation_rejects_bad_length(client, car, address):
    response = client.put("/vehicle/navigation", json={"address": address})
    assert response.status_code == 422
    assert car.destination is None


def test_start_charging_sets_flag(client, car):
    response = client.post("/vehicle/charging/start", headers=CONFIRMED)
    assert response.status_code == 200
    assert response.json()["is_charging"] is True
    assert car.is_charging is True


def test_start_charging_twice_is_idempotent(client):
    client.post("/vehicle/charging/start", headers=CONFIRMED)
    response = client.post("/vehicle/charging/start", headers=CONFIRMED)
    assert response.status_code == 200
    assert response.json()["is_charging"] is True


def test_start_charging_with_full_battery_conflicts(client, car):
    car.battery_percent = 100
    response = client.post("/vehicle/charging/start", headers=CONFIRMED)
    assert response.status_code == 409
    assert response.json()["detail"] == "battery is already full"
    assert car.is_charging is False


def test_stop_charging_clears_flag(client, car):
    car.is_charging = True
    response = client.post("/vehicle/charging/stop", headers=CONFIRMED)
    assert response.status_code == 200
    assert response.json()["is_charging"] is False


def test_stop_charging_when_not_charging_is_a_no_op(client):
    response = client.post("/vehicle/charging/stop", headers=CONFIRMED)
    assert response.status_code == 200
    assert response.json()["is_charging"] is False


def test_write_endpoint_rejects_get_with_405(client):
    assert client.get("/vehicle/doors/lock").status_code == 405


@pytest.mark.parametrize("start, by_degrees, expected", [
    (18, 2, 20), (24, 2, 26), (26, -3, 23), (20.1, 0.2, 20.3), (26, 2, 28), (18, -2, 16),
])
def test_change_climate_counts_from_the_current_temperature(client, car, start, by_degrees, expected):
    car.cabin_temp_celsius = start
    response = client.post("/vehicle/climate/change", json={"by_degrees": by_degrees})
    assert response.status_code == 200
    assert response.json() == {"previous_celsius": start, "cabin_temp_celsius": expected}
    assert car.cabin_temp_celsius == expected


@pytest.mark.parametrize("start, by_degrees", [(27, 2), (17, -2), (28, 0.1)])
def test_change_climate_past_a_limit_is_a_conflict_and_changes_nothing(client, car, start, by_degrees):
    car.cabin_temp_celsius = start
    response = client.post("/vehicle/climate/change", json={"by_degrees": by_degrees})
    assert response.status_code == 409
    assert "16 to 28" in response.json()["detail"]
    assert car.cabin_temp_celsius == start


@pytest.mark.parametrize("body", [{}, {"by_degrees": "warm"}, {"by_degrees": 13}])
def test_change_climate_rejects_bad_requests(client, car, body):
    response = client.post("/vehicle/climate/change", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "by_degrees"]
    assert car.cabin_temp_celsius == 21.0
