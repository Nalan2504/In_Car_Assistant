import time

from google import genai
from google.genai import types

from llm.base import LLMProvider
from llm.types import LLMResult, Message

ROLES = {"user": "user", "assistant": "model"}
STOP_REASONS = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}


def stop_reason_of(response) -> str:
    if not response.candidates:
        return "unknown"
    reason = response.candidates[0].finish_reason
    name = getattr(reason, "name", None) or str(reason or "UNKNOWN")
    return STOP_REASONS.get(name, name.lower())


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str, api_key: str | None = None, client=None, timeout_s: float = 30.0):
        self.model = model
        self.client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_s * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        contents = [types.Content(role=ROLES[m.role], parts=[types.Part(text=m.content)]) for m in messages]
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens)
        started = time.perf_counter()
        response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
        latency_ms = (time.perf_counter() - started) * 1000
        usage = response.usage_metadata
        answer_tokens = getattr(usage, "candidates_token_count", None) or 0
        thinking_tokens = getattr(usage, "thoughts_token_count", None) or 0
        return LLMResult(
            text=response.text or "",
            provider=self.name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", None) or 0,
            output_tokens=answer_tokens + thinking_tokens,
            stop_reason=stop_reason_of(response),
            latency_ms=latency_ms,
        )
