def test_battery_reports_state(client, car):
    car.battery_percent = 10
    response = client.get("/vehicle/battery")
    assert response.status_code == 200
    assert response.json() == {"battery_percent": 10}


def test_range_is_proportional_to_battery(client, car):
    car.battery_percent = 50
    response = client.get("/vehicle/range")
    assert response.status_code == 200
    assert response.json() == {"range_km": 200.0}


def test_range_is_zero_when_battery_empty(client, car):
    car.battery_percent = 0
    assert client.get("/vehicle/range").json() == {"range_km": 0.0}


def test_range_at_full_battery_is_max_range(client, car):
    car.battery_percent = 100
    assert client.get("/vehicle/range").json() == {"range_km": 400.0}


def test_status_has_all_fields_with_default_values(client):
    response = client.get("/vehicle")
    assert response.status_code == 200
    assert response.json() == {
        "battery_percent": 80,
        "range_km": 320.0,
        "locked": True,
        "cabin_temp_celsius": 21.0,
        "destination": None,
        "is_charging": False,
    }


def test_unknown_path_returns_404(client):
    assert client.get("/vehicle/wings").status_code == 404


def test_read_endpoint_rejects_post_with_405(client):
    assert client.post("/vehicle/battery").status_code == 405
