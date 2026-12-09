from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import APIRouter, Depends, FastAPI, HTTPException

from auth.guard import require_api_key, require_confirmation
from auth.keys import get_key_ring
from vehicle_api.models import (
    BatteryResponse,
    ClimateChangeRequest,
    ClimateChangeResponse,
    ClimateRequest,
    NavigationRequest,
    RangeResponse,
    VehicleStatus,
)
from vehicle_api.state import Car, ChargingError, TemperatureLimitError


@asynccontextmanager
async def check_keys_at_startup(app: FastAPI):
    get_key_ring()
    yield


app = FastAPI(title="Mock Vehicle API", lifespan=check_keys_at_startup)
vehicle = APIRouter(dependencies=[Depends(require_api_key)])


@lru_cache
def get_car() -> Car:
    return Car()


def to_status(car: Car) -> VehicleStatus:
    return VehicleStatus(
        battery_percent=car.battery_percent,
        range_km=car.range_km(),
        locked=car.locked,
        cabin_temp_celsius=car.cabin_temp_celsius,
        destination=car.destination,
        is_charging=car.is_charging,
    )


@vehicle.get("/vehicle", response_model=VehicleStatus)
def vehicle_status(car: Car = Depends(get_car)):
    return to_status(car)


@vehicle.get("/vehicle/battery", response_model=BatteryResponse)
def battery(car: Car = Depends(get_car)):
    return BatteryResponse(battery_percent=car.battery_percent)


@vehicle.get("/vehicle/range", response_model=RangeResponse)
def range_km(car: Car = Depends(get_car)):
    return RangeResponse(range_km=car.range_km())


@vehicle.put("/vehicle/climate", response_model=VehicleStatus)
def set_climate(request: ClimateRequest, car: Car = Depends(get_car)):
    car.set_temperature(request.celsius)
    return to_status(car)


@vehicle.post("/vehicle/climate/change", response_model=ClimateChangeResponse)
def change_climate(request: ClimateChangeRequest, car: Car = Depends(get_car)):
    previous = car.cabin_temp_celsius
    try:
        car.change_temperature(request.by_degrees)
    except TemperatureLimitError as error:
        raise HTTPException(status_code=409, detail=str(error))
    return ClimateChangeResponse(previous_celsius=previous, cabin_temp_celsius=car.cabin_temp_celsius)


@vehicle.post("/vehicle/doors/lock", response_model=VehicleStatus)
def lock_doors(car: Car = Depends(get_car)):
    car.lock()
    return to_status(car)


@vehicle.post("/vehicle/doors/unlock", response_model=VehicleStatus, dependencies=[Depends(require_confirmation)])
def unlock_doors(car: Car = Depends(get_car)):
    car.unlock()
    return to_status(car)


@vehicle.put("/vehicle/navigation", response_model=VehicleStatus)
def set_navigation(request: NavigationRequest, car: Car = Depends(get_car)):
    car.set_destination(request.address)
    return to_status(car)


@vehicle.post("/vehicle/charging/start", response_model=VehicleStatus, dependencies=[Depends(require_confirmation)])
def start_charging(car: Car = Depends(get_car)):
    try:
        car.start_charging()
    except ChargingError as error:
        raise HTTPException(status_code=409, detail=str(error))
    return to_status(car)


@vehicle.post("/vehicle/charging/stop", response_model=VehicleStatus, dependencies=[Depends(require_confirmation)])
def stop_charging(car: Car = Depends(get_car)):
    car.stop_charging()
    return to_status(car)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(vehicle)
