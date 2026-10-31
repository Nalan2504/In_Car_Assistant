import sys
from typing import Literal

from pydantic import BaseModel

from llm.config import get_provider
from llm.types import Message


class CarIntent(BaseModel):
    action: Literal["set_temperature", "lock", "unlock", "start_charging", "stop_charging"]
    celsius: float | None = None


def show(label, result):
    print(f"  {label}: provider={result.provider} model={result.model} "
          f"tokens in/out={result.input_tokens}/{result.output_tokens} "
          f"latency={result.latency_ms:.0f}ms stop={result.stop_reason}")


def main():
    provider = get_provider(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Using {provider.name} / {provider.model}")

    result = provider.generate([Message(role="user", content="Say hi in 3 words.")], max_tokens=200)
    print(f"  text: {result.text!r}")
    show("generate", result)

    request = [Message(role="user", content="Please set the cabin to 22 degrees.")]
    structured = provider.generate_structured(request, CarIntent, system="You control a car.", max_tokens=300)
    print(f"  parsed: {structured.parsed}")
    for number, attempt in enumerate(structured.attempts, start=1):
        show(f"attempt {number}", attempt)


main()
