import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from llm.types import LLMResult, Message

T = TypeVar("T", bound=BaseModel)

FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
EMPTY_REPLY = "(empty reply)"


class StructuredOutputError(Exception):
    pass


@dataclass
class StructuredResult(Generic[T]):
    parsed: T
    attempts: list[LLMResult]


def extract_json(text: str) -> str:
    fenced = FENCE.search(text)
    return fenced.group(1) if fenced else text.strip()


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        ...

    def generate_structured(
        self,
        messages: list[Message],
        schema: type[T],
        system: str | None = None,
        max_tokens: int = 1024,
        max_repairs: int = 1,
    ) -> StructuredResult[T]:
        instruction = (
            "Reply with only a JSON object that matches this JSON schema, and no other text:\n"
            + json.dumps(schema.model_json_schema())
        )
        full_system = f"{system}\n\n{instruction}" if system else instruction
        history = list(messages)
        attempts: list[LLMResult] = []
        last_error: ValidationError | None = None
        for _ in range(max_repairs + 1):
            result = self.generate(history, system=full_system, max_tokens=max_tokens)
            attempts.append(result)
            try:
                return StructuredResult(schema.model_validate_json(extract_json(result.text)), attempts)
            except ValidationError as error:
                last_error = error
                history = history + [
                    Message(role="assistant", content=result.text or EMPTY_REPLY),
                    Message(role="user", content=f"Your reply was invalid: {error}. Reply again with only the corrected JSON."),
                ]
        raise StructuredOutputError(f"no valid {schema.__name__} after {len(attempts)} attempts") from last_error
