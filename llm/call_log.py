import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


def percentile(sorted_values: list[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    return sorted_values[max(0, math.ceil(fraction * len(sorted_values)) - 1)]


class CallLog:
    def __init__(self, path: str | Path | None = None, prices: dict[str, tuple[float, float]] | None = None):
        self.path = Path(path) if path else None
        self.prices = prices or {}
        self.events: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: dict) -> None:
        entry = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        self.events.append(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, default=str) + "\n")

    def of(self, name: str) -> list[dict]:
        return [event for event in self.events if event["event"] == name]

    def cost_usd(self, successes: list[dict]) -> float:
        total = 0.0
        for event in successes:
            price_in, price_out = self.prices.get(event["model"], (0.0, 0.0))
            total += (event.get("input_tokens", 0) * price_in + event.get("output_tokens", 0) * price_out) / 1_000_000
        return total

    def summary(self) -> dict:
        attempts = self.of("llm_attempt")
        successes = [event for event in attempts if event["ok"]]
        latencies = sorted(event["latency_ms"] for event in successes)
        tools = self.of("tool_call")
        return {
            "llm_calls": len(successes),
            "llm_failed_attempts": len(attempts) - len(successes),
            "fallbacks": sum(1 for event in successes if event["fallback"]),
            "input_tokens": sum(event.get("input_tokens", 0) for event in successes),
            "output_tokens": sum(event.get("output_tokens", 0) for event in successes),
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p95": percentile(latencies, 0.95),
            "tool_calls": len(tools),
            "tool_errors": sum(1 for event in tools if not event["ok"]),
            "cost_usd": round(self.cost_usd(successes), 6),
        }
