import httpx
import openai
import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel

from llm.base import LLMProvider
from llm.resilient import AllProvidersFailed, ResilientProvider, classify
from llm.types import LLMResult, Message

USER = [Message(role="user", content="Lock the car")]


class HttpError(Exception):
    def __init__(self, status_code, retry_after=None):
        super().__init__(f"http {status_code}")
        self.status_code = status_code
        if retry_after is not None:
            self.response = httpx.Response(status_code, headers={"retry-after": str(retry_after)})


class ReadTimeout(Exception):
    pass


class Scripted(LLMProvider):
    def __init__(self, name, outcomes):
        self.name = name
        self.model = f"{name}-model"
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate(self, messages, system=None, max_tokens=1024):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResult(
            text=outcome, provider=self.name, model=self.model, input_tokens=3, output_tokens=2,
            stop_reason="end_turn", latency_ms=5.0,
        )


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make(providers, rng=lambda: 1.0, **kwargs):
    clock = Clock()
    events = []
    resilient = ResilientProvider(
        providers, sleep=clock.sleep, clock=clock.time, rng=rng, on_event=events.append, **kwargs
    )
    return resilient, clock, events


def test_a_healthy_provider_is_called_once_without_waiting():
    primary = Scripted("a", ["hi"])
    resilient, clock, _ = make([primary])
    assert resilient.generate(USER).text == "hi"
    assert primary.calls == 1 and clock.sleeps == []


def test_rate_limit_is_retried_with_doubling_delays():
    primary = Scripted("a", [HttpError(429), HttpError(429), "hi"])
    resilient, clock, _ = make([primary], base_delay_s=1.0)
    assert resilient.generate(USER).text == "hi"
    assert primary.calls == 3
    assert clock.sleeps == [1.0, 2.0]


def test_jitter_scales_every_delay_down_randomly():
    primary = Scripted("a", [HttpError(503), HttpError(503), "hi"])
    resilient, clock, _ = make([primary], rng=lambda: 0.5, base_delay_s=1.0)
    resilient.generate(USER)
    assert clock.sleeps == [0.5, 1.0]


def test_delay_never_exceeds_the_cap():
    primary = Scripted("a", [HttpError(503)] * 5 + ["hi"])
    resilient, clock, _ = make([primary], max_attempts=6, base_delay_s=1.0, max_delay_s=3.0, deadline_s=1000)
    resilient.generate(USER)
    assert max(clock.sleeps) == 3.0


def test_retry_after_header_is_honoured():
    primary = Scripted("a", [HttpError(429, retry_after=7), "hi"])
    resilient, clock, _ = make([primary], rng=lambda: 0.0, base_delay_s=1.0, max_delay_s=20.0)
    resilient.generate(USER)
    assert clock.sleeps == [7.0]


def test_permanent_error_is_not_retried_and_falls_back_at_once():
    primary = Scripted("a", [HttpError(404)])
    backup = Scripted("b", ["from backup"])
    resilient, clock, _ = make([primary, backup])
    result = resilient.generate(USER)
    assert result.text == "from backup" and result.provider == "b"
    assert primary.calls == 1 and clock.sleeps == []


def test_exhausted_retries_fall_back_to_the_next_provider():
    primary = Scripted("a", [HttpError(503)] * 3)
    backup = Scripted("b", ["from backup"])
    resilient, _, events = make([primary, backup], max_attempts=3)
    assert resilient.generate(USER).text == "from backup"
    assert primary.calls == 3 and backup.calls == 1
    assert events[-1]["fallback"] is True and events[-1]["ok"] is True


def test_when_everything_fails_the_error_lists_every_attempt():
    primary = Scripted("a", [HttpError(503)] * 2)
    backup = Scripted("b", [HttpError(400)])
    resilient, _, _ = make([primary, backup], max_attempts=2)
    with pytest.raises(AllProvidersFailed) as error:
        resilient.generate(USER)
    failures = error.value.failures
    assert [(f.provider, f.attempt, f.kind) for f in failures] == [
        ("a", 1, "transient"), ("a", 2, "transient"), ("b", 1, "permanent"),
    ]


def test_the_deadline_stops_further_retries():
    primary = Scripted("a", [HttpError(503)] * 10)
    resilient, clock, _ = make([primary], max_attempts=10, base_delay_s=4.0, max_delay_s=100.0, deadline_s=5.0)
    with pytest.raises(AllProvidersFailed):
        resilient.generate(USER)
    assert primary.calls == 2
    assert clock.now <= 5.0


def test_timeouts_are_retried_by_name():
    primary = Scripted("a", [ReadTimeout("slow"), "hi"])
    resilient, _, _ = make([primary])
    assert resilient.generate(USER).text == "hi"


def test_events_describe_each_attempt():
    primary = Scripted("a", [HttpError(429), "hi"])
    resilient, _, events = make([primary])
    resilient.generate(USER)
    failed, succeeded = events
    assert (failed["ok"], failed["kind"], failed["attempt"], failed["provider"]) == (False, "rate_limit", 1, "a")
    assert (succeeded["ok"], succeeded["attempt"], succeeded["input_tokens"]) == (True, 2, 3)
    assert succeeded["fallback"] is False


def test_at_least_one_provider_is_required():
    with pytest.raises(ValueError):
        ResilientProvider([])


class Command(BaseModel):
    action: str


def test_structured_output_survives_a_transient_failure_in_the_middle():
    primary = Scripted("a", [HttpError(503), "nonsense", '{"action": "lock"}'])
    resilient, _, _ = make([primary])
    result = resilient.generate_structured(USER, Command, max_repairs=1)
    assert result.parsed == Command(action="lock")
    assert primary.calls == 3


@pytest.mark.parametrize("error, expected", [
    (HttpError(429), "rate_limit"),
    (HttpError(408), "transient"),
    (HttpError(500), "transient"),
    (HttpError(503), "transient"),
    (HttpError(400), "permanent"),
    (HttpError(401), "permanent"),
    (HttpError(404), "permanent"),
    (TimeoutError(), "transient"),
    (ConnectionError(), "transient"),
    (ValueError("bug"), "permanent"),
])
def test_classify_generic_errors(error, expected):
    assert classify(error) == expected


def test_classify_real_openai_errors():
    request = httpx.Request("POST", "http://x")
    limit = openai.RateLimitError("slow", response=httpx.Response(429, request=request), body=None)
    assert classify(limit) == "rate_limit"
    assert classify(openai.APITimeoutError(request=request)) == "transient"
    assert classify(openai.APIConnectionError(request=request)) == "transient"
    gone = openai.APIStatusError("gone", response=httpx.Response(410, request=request), body=None)
    assert classify(gone) == "permanent"


def test_classify_real_gemini_errors():
    assert classify(genai_errors.ClientError(429, {"error": {"message": "quota"}})) == "rate_limit"
    assert classify(genai_errors.ClientError(404, {"error": {"message": "gone"}})) == "permanent"
    assert classify(genai_errors.ServerError(503, {"error": {"message": "busy"}})) == "transient"


def gemini_quota_error():
    return genai_errors.ClientError(429, {"error": {
        "message": "Quota exceeded. Please retry in 43.59s.",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "43s"}],
    }})


def test_gemini_retry_delay_in_the_error_details_is_read():
    from llm.resilient import retry_after_s
    assert retry_after_s(gemini_quota_error()) == 43.0


def test_retry_delay_is_found_in_the_message_when_details_are_missing():
    from llm.resilient import retry_after_s
    assert retry_after_s(Exception("Please retry in 12.5s.")) == 12.5
    assert retry_after_s(Exception("something else")) is None


def test_an_advised_wait_longer_than_the_normal_cap_is_honoured_if_it_fits_the_deadline():
    primary = Scripted("a", [gemini_quota_error(), "hi"])
    resilient, clock, _ = make([primary], rng=lambda: 0.0, max_delay_s=20.0, deadline_s=60.0)
    assert resilient.generate(USER).text == "hi"
    assert clock.sleeps == [43.0]


def test_an_advised_wait_beyond_the_deadline_falls_back_without_sleeping():
    primary = Scripted("a", [gemini_quota_error()])
    backup = Scripted("b", ["from backup"])
    resilient, clock, _ = make([primary, backup], deadline_s=30.0)
    assert resilient.generate(USER).text == "from backup"
    assert clock.sleeps == []
