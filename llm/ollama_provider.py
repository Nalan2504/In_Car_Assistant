import time

import httpx

from llm.base import LLMProvider
from llm.types import LLMResult, Message

DEFAULT_URL = "http://localhost:11434"
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, model: str, client=None, base_url: str = DEFAULT_URL, timeout_s: float = 120.0,
                 context_tokens: int = 8192):
        self.model = model
        self.context_tokens = context_tokens
        self.client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        payload = [{"role": "system", "content": system}] if system else []
        payload += [{"role": m.role, "content": m.content} for m in messages]
        started = time.perf_counter()
        response = self.client.post("/api/chat", json={
            "model": self.model,
            "messages": payload,
            "stream": False,
            "think": False,
            "options": {"num_predict": max_tokens, "num_ctx": self.context_tokens, "temperature": 0},
        })
        latency_ms = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        body = response.json()
        reason = body.get("done_reason")
        return LLMResult(
            text=body["message"].get("content") or "",
            provider=self.name,
            model=body.get("model", self.model),
            input_tokens=body.get("prompt_eval_count") or 0,
            output_tokens=body.get("eval_count") or 0,
            stop_reason=STOP_REASONS.get(reason, reason or "unknown"),
            latency_ms=latency_ms,
        )
