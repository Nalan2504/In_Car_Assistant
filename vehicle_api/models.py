from pydantic import BaseModel, Field

MIN_CELSIUS = 16
MAX_CELSIUS = 28
MAX_CHANGE = MAX_CELSIUS - MIN_CELSIUS


class BatteryResponse(BaseModel):
    battery_percent: int = Field(ge=0, le=100, description="Battery charge in percent")


class RangeResponse(BaseModel):
    range_km: float = Field(ge=0, description="Remaining driving range in kilometres")


class VehicleStatus(BaseModel):
    battery_percent: int = Field(ge=0, le=100, description="Battery charge in percent")
    range_km: float = Field(ge=0, description="Remaining driving range in kilometres")
    locked: bool = Field(description="True if all doors are locked")
    cabin_temp_celsius: float = Field(ge=MIN_CELSIUS, le=MAX_CELSIUS, description="Target cabin temperature")
    destination: str | None = Field(default=None, description="Current navigation destination, or null if none")
    is_charging: bool = Field(description="True if the vehicle is charging")


class ClimateRequest(BaseModel):
    celsius: float = Field(ge=MIN_CELSIUS, le=MAX_CELSIUS, description="Target cabin temperature in Celsius")


class ClimateChangeRequest(BaseModel):
    by_degrees: float = Field(
        ge=-MAX_CHANGE, le=MAX_CHANGE, description="Degrees Celsius to add: positive is warmer, negative is colder"
    )


class ClimateChangeResponse(BaseModel):
    previous_celsius: float = Field(description="Cabin temperature before the change")
    cabin_temp_celsius: float = Field(description="Cabin temperature now")


class NavigationRequest(BaseModel):
    address: str = Field(min_length=1, max_length=200, description="Navigation destination address")

