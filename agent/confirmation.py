import re
import time
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from agent.tools import Tool

VALID_FOR_S = 60.0
CANCELLED_ANSWER = "Okay, I will not do that."
YES = {"yes", "yes please", "yeah", "yep", "yes do it", "yes i confirm", "i confirm", "confirm", "ja", "ja bitte"}
NO = {"no", "no thanks", "no thank you", "nope", "cancel", "stop", "dont", "do not", "nein", "nein danke", "abbrechen"}


@dataclass(frozen=True)
class PendingAction:
    tool: Tool
    arguments: BaseModel
    expires_at: float

    @classmethod
    def create(cls, tool: Tool, arguments: BaseModel, now: float | None = None) -> "PendingAction":
        return cls(tool, arguments, (time.monotonic() if now is None else now) + VALID_FOR_S)

    @property
    def question(self) -> str:
        return f"{self.tool.confirm_question} Reply yes to confirm."

    def expired(self, now: float | None = None) -> bool:
        return (time.monotonic() if now is None else now) >= self.expires_at


def read_reply(text: str) -> Literal["yes", "no"] | None:
    words = " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("'", "").replace("’", "")).split())
    if words in YES:
        return "yes"
    return "no" if words in NO else None
