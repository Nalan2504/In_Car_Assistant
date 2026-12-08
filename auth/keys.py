import os
import secrets
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv

Scope = Literal["read", "write"]
READ_VAR = "VEHICLE_READ_KEY"
WRITE_VAR = "VEHICLE_WRITE_KEY"
MIN_KEY_LENGTH = 32


class KeyRing:
    def __init__(self, read_key: str, write_key: str):
        for name, key in ((READ_VAR, read_key), (WRITE_VAR, write_key)):
            if len(key) < MIN_KEY_LENGTH:
                raise ValueError(f"{name} is missing or too short; run: python -m auth.create_keys")
        if read_key == write_key:
            raise ValueError(f"{READ_VAR} and {WRITE_VAR} must be different")
        self._scopes_by_key: list[tuple[bytes, frozenset[Scope]]] = [
            (read_key.encode(), frozenset({"read"})),
            (write_key.encode(), frozenset({"read", "write"})),
        ]

    def scopes_for(self, presented: str) -> frozenset[Scope]:
        for key, scopes in self._scopes_by_key:
            if secrets.compare_digest(presented.encode(), key):
                return scopes
        return frozenset()


@lru_cache
def get_key_ring() -> KeyRing:
    load_dotenv()
    return KeyRing(os.environ.get(READ_VAR, ""), os.environ.get(WRITE_VAR, ""))
