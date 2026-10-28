from functools import lru_cache

from fastapi import Depends, FastAPI

from vehicle_api.models import BatteryResponse, RangeResponse, VehicleStatus
from vehicle_api.state import Car

app = FastAPI(title="Mock Vehicle API")


@lru_cache
def get_car() -> Car:
    return Car()


@app.get("/vehicle", response_model=VehicleStatus)
def vehicle_status(car: Car = Depends(get_car)):
    return VehicleStatus(
        battery_percent=car.battery_percent,
        range_km=car.range_km(),
        locked=car.locked,
        cabin_temp_celsius=car.cabin_temp_celsius,
    )


@app.get("/vehicle/battery", response_model=BatteryResponse)
def battery(car: Car = Depends(get_car)):
    return BatteryResponse(battery_percent=car.battery_percent)


@app.get("/vehicle/range", response_model=RangeResponse)
def range_km(car: Car = Depends(get_car)):
    return RangeResponse(range_km=car.range_km())
