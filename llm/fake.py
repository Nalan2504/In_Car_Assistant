from llm.base import LLMProvider
from llm.types import LLMResult, Message


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1024) -> LLMResult:
        self.calls.append({"messages": list(messages), "system": system, "max_tokens": max_tokens})
        if not self.replies:
            raise AssertionError("FakeProvider ran out of scripted replies")
        text = self.replies.pop(0)
        return LLMResult(
            text=text,
            provider=self.name,
            model="fake-1",
            input_tokens=sum(len(m.content) for m in messages),
            output_tokens=len(text),
            stop_reason="end_turn",
            latency_ms=0.0,
        )
