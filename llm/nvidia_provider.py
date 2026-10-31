import time

from openai import OpenAI

from llm.base import LLMProvider
from llm.types import LLMResult, Message

BASE_URL = "https://integrate.api.nvidia.com/v1"
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens"}


class NvidiaProvider(LLMProvider):
    name = "nvidia"

    def __init__(self, model: str, api_key: str | None = None, client=None, timeout_s: float = 30.0):
        self.model = model
        self.client = client or OpenAI(base_url=BASE_URL, api_key=api_key, timeout=timeout_s, max_retries=0)

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        payload = [{"role": "system", "content": system}] if system else []
        payload += [{"role": m.role, "content": m.content} for m in messages]
        started = time.perf_counter()
        response = self.client.chat.completions.create(model=self.model, messages=payload, max_tokens=max_tokens)
        latency_ms = (time.perf_counter() - started) * 1000
        choice = response.choices[0]
        reason = choice.finish_reason
        return LLMResult(
            text=choice.message.content or "",
            provider=self.name,
            model=response.model,
            input_tokens=getattr(response.usage, "prompt_tokens", None) or 0,
            output_tokens=getattr(response.usage, "completion_tokens", None) or 0,
            stop_reason=STOP_REASONS.get(reason, reason or "unknown"),
            latency_ms=latency_ms,
        )
