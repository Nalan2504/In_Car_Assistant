from vehicle_api.models import MAX_CELSIUS, MIN_CELSIUS

MAX_RANGE_KM = 400.0


class ChargingError(Exception):
    pass


class TemperatureLimitError(Exception):
    pass


class Car:
    def __init__(self, battery_percent=80, locked=True, cabin_temp_celsius=21.0):
        self.battery_percent = battery_percent
        self.locked = locked
        self.cabin_temp_celsius = cabin_temp_celsius
        self.destination = None
        self.is_charging = False

    def range_km(self):
        return self.battery_percent * MAX_RANGE_KM / 100

    def set_temperature(self, celsius):
        self.cabin_temp_celsius = celsius

    def change_temperature(self, by_degrees):
        target = round(self.cabin_temp_celsius + by_degrees, 1)
        if not MIN_CELSIUS <= target <= MAX_CELSIUS:
            raise TemperatureLimitError(
                f"not changed: the cabin is at {self.cabin_temp_celsius:g} and would become {target:g}, "
                f"but the allowed range is {MIN_CELSIUS} to {MAX_CELSIUS}"
            )
        self.cabin_temp_celsius = target

    def lock(self):
        self.locked = True

    def unlock(self):
        self.locked = False

    def set_destination(self, address):
        self.destination = address

    def start_charging(self):
        if self.is_charging:
            return
        if self.battery_percent >= 100:
            raise ChargingError("battery is already full")
        self.is_charging = True

    def stop_charging(self):
        self.is_charging = False
