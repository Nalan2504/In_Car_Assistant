import random
import re
import time
from dataclasses import dataclass
from typing import Callable, Literal

from llm.base import LLMProvider
from llm.types import LLMResult, Message

Kind = Literal["rate_limit", "transient", "permanent"]
TRANSIENT_NAME_PARTS = ("Timeout", "Connect", "Network", "RemoteProtocol", "ReadError")


@dataclass(frozen=True)
class Failure:
    provider: str
    model: str
    attempt: int
    kind: Kind
    message: str


class AllProvidersFailed(Exception):
    def __init__(self, failures: list[Failure]):
        self.failures = failures
        summary = "; ".join(f"{f.provider} attempt {f.attempt}: {f.kind}" for f in failures)
        super().__init__(f"all providers failed ({summary})")


def status_of(error: Exception) -> int | None:
    for attribute in ("status_code", "code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int):
            return value
    value = getattr(getattr(error, "response", None), "status_code", None)
    return value if isinstance(value, int) else None


def classify(error: Exception) -> Kind:
    status = status_of(error)
    if status == 429:
        return "rate_limit"
    if status is not None:
        return "transient" if status == 408 or status >= 500 else "permanent"
    if isinstance(error, (TimeoutError, ConnectionError)):
        return "transient"
    if any(part in type(error).__name__ for part in TRANSIENT_NAME_PARTS):
        return "transient"
    return "permanent"


RETRY_DELAY = re.compile(r"^([0-9.]+)s$")
RETRY_IN_TEXT = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)


def advised_in_details(error: Exception) -> float | None:
    payload = getattr(error, "response_json", None) or getattr(error, "details", None)
    if isinstance(payload, dict):
        payload = payload.get("error", payload).get("details", [])
    for item in payload if isinstance(payload, list) else []:
        match = RETRY_DELAY.match(str(item.get("retryDelay", ""))) if isinstance(item, dict) else None
        if match:
            return float(match.group(1))
    match = RETRY_IN_TEXT.search(str(error))
    return float(match.group(1)) if match else None


def retry_after_s(error: Exception) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", None)
    if headers is not None:
        try:
            value = headers.get("retry-after")
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            pass
    return advised_in_details(error)


class ResilientProvider(LLMProvider):
    name = "resilient"

    def __init__(
        self,
        providers: list[LLMProvider],
        max_attempts: int = 3,
        base_delay_s: float = 1.0,
        max_delay_s: float = 20.0,
        deadline_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        on_event: Callable[[dict], None] | None = None,
    ):
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.deadline_s = deadline_s
        self.sleep = sleep
        self.clock = clock
        self.rng = rng
        self.on_event = on_event

    def emit(self, **event) -> None:
        if self.on_event:
            self.on_event({"event": "llm_attempt", **event})

    def backoff(self, attempt: int, error: Exception) -> float:
        ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        delay = self.rng() * ceiling
        advised = retry_after_s(error)
        return delay if advised is None else max(delay, advised)

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        started = self.clock()
        failures: list[Failure] = []
        for position, provider in enumerate(self.providers):
            model = getattr(provider, "model", "")
            for attempt in range(1, self.max_attempts + 1):
                attempt_started = self.clock()
                try:
                    result = provider.generate(messages, system=system, max_tokens=max_tokens)
                except Exception as error:
                    kind = classify(error)
                    failures.append(Failure(provider.name, model, attempt, kind, str(error)[:200]))
                    self.emit(
                        provider=provider.name, model=model, attempt=attempt, ok=False, kind=kind,
                        error=str(error)[:200], fallback=position > 0,
                        latency_ms=(self.clock() - attempt_started) * 1000,
                    )
                    if kind == "permanent" or attempt == self.max_attempts:
                        break
                    delay = self.backoff(attempt, error)
                    if self.clock() - started + delay > self.deadline_s:
                        break
                    self.sleep(delay)
                else:
                    self.emit(
                        provider=provider.name, model=result.model, attempt=attempt, ok=True, kind=None,
                        error=None, fallback=position > 0, latency_ms=result.latency_ms,
                        input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                    )
                    return result
        raise AllProvidersFailed(failures)
