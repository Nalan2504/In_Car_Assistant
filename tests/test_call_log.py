import json

from llm.call_log import CallLog, percentile
from llm.resilient import ResilientProvider
from llm.types import LLMResult, Message


def attempt(ok=True, model="m", latency=100.0, fallback=False, tokens_in=10, tokens_out=5):
    return {"event": "llm_attempt", "ok": ok, "model": model, "latency_ms": latency, "fallback": fallback,
            "input_tokens": tokens_in, "output_tokens": tokens_out}


def test_events_get_a_timestamp_and_are_kept_in_memory():
    log = CallLog()
    log.record({"event": "x", "value": 1})
    assert log.events[0]["value"] == 1 and "ts" in log.events[0]


def test_events_are_written_as_json_lines_and_appended(tmp_path):
    path = tmp_path / "logs" / "calls.jsonl"
    CallLog(path).record({"event": "a"})
    CallLog(path).record({"event": "b"})
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["event"] for line in lines] == ["a", "b"]


def test_summary_counts_calls_failures_fallbacks_and_tokens():
    log = CallLog()
    for event in [attempt(), attempt(ok=False), attempt(fallback=True, tokens_in=20, tokens_out=1)]:
        log.record(event)
    summary = log.summary()
    assert summary["llm_calls"] == 2
    assert summary["llm_failed_attempts"] == 1
    assert summary["fallbacks"] == 1
    assert (summary["input_tokens"], summary["output_tokens"]) == (30, 6)


def test_summary_reports_median_and_95th_percentile_latency():
    log = CallLog()
    for latency in range(100, 2100, 100):
        log.record(attempt(latency=float(latency)))
    summary = log.summary()
    assert summary["latency_ms_median"] == 1050.0
    assert summary["latency_ms_p95"] == 1900.0


def test_summary_of_an_empty_log_does_not_crash():
    summary = CallLog().summary()
    assert summary["llm_calls"] == 0
    assert summary["latency_ms_median"] is None and summary["latency_ms_p95"] is None


def test_tool_calls_and_errors_are_counted():
    log = CallLog()
    log.record({"event": "tool_call", "ok": True})
    log.record({"event": "tool_call", "ok": False})
    assert (log.summary()["tool_calls"], log.summary()["tool_errors"]) == (2, 1)


def test_cost_uses_the_price_table_and_is_zero_for_unknown_models():
    log = CallLog(prices={"paid": (2.0, 10.0)})
    log.record(attempt(model="paid", tokens_in=1_000_000, tokens_out=100_000))
    log.record(attempt(model="free", tokens_in=1_000_000, tokens_out=1_000_000))
    assert log.summary()["cost_usd"] == 3.0


def test_percentile_edge_cases():
    assert percentile([], 0.95) is None
    assert percentile([7.0], 0.95) == 7.0


class Ok:
    name = "p"
    model = "p-model"

    def generate(self, messages, system=None, max_tokens=1024):
        return LLMResult(text="hi", provider="p", model="p-model", input_tokens=4, output_tokens=2,
                         stop_reason="end_turn", latency_ms=12.0)


def test_the_log_plugs_into_the_resilient_provider_as_its_event_hook():
    log = CallLog()
    ResilientProvider([Ok()], on_event=log.record).generate([Message(role="user", content="hi")])
    assert log.summary()["llm_calls"] == 1
    assert log.events[0]["provider"] == "p"
