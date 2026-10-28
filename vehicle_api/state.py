MAX_RANGE_KM = 400.0


class Car:
    def __init__(self, battery_percent=80, locked=True, cabin_temp_celsius=21.0):
        self.battery_percent = battery_percent
        self.locked = locked
        self.cabin_temp_celsius = cabin_temp_celsius

    def range_km(self):
        return self.battery_percent * MAX_RANGE_KM / 100
