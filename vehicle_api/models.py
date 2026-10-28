from pydantic import BaseModel, Field


class BatteryResponse(BaseModel):
    battery_percent: int = Field(ge=0, le=100, description="Battery charge in percent")


class RangeResponse(BaseModel):
    range_km: float = Field(ge=0, description="Remaining driving range in kilometres")


class VehicleStatus(BaseModel):
    battery_percent: int = Field(ge=0, le=100, description="Battery charge in percent")
    range_km: float = Field(ge=0, description="Remaining driving range in kilometres")
    locked: bool = Field(description="True if all doors are locked")
    cabin_temp_celsius: float = Field(ge=16, le=28, description="Target cabin temperature")
