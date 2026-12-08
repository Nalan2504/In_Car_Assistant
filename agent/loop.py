import json
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from agent.executor import ToolExecutor
from agent.tools import ToolCallError, describe_tools, validate_call
from llm.base import LLMProvider, StructuredOutputError
from llm.call_log import CallLog
from llm.resilient import AllProvidersFailed
from llm.types import Message

FAILURE_ANSWER = "Sorry, I could not process that request. Please try again."
STEP_LIMIT_ANSWER = "Sorry, I could not finish that request. Please try rephrasing it."

SYSTEM_PROMPT = """You are the assistant of a car. You control the car only through the tools listed below.

Tools:
{tools}

Every reply must be one JSON object with a short "thought" and exactly one of:
  a tool call:   {{"thought": "...", "action": {{"tool": "get_range_km", "arguments": {{}}}}}}
  the answer:    {{"thought": "...", "final_answer": "..."}}

Rules:
- Never guess facts about the car. Read them with a tool.
- Make one tool call per step, then wait for the Observation.
- If an Observation has "ok": false, read the error. Do not repeat the identical call. Fix the arguments or explain the problem to the user.
- If an Observation has "outcome_unknown": true, check the car with get_vehicle_status before repeating the action.
- If you lack information, for example by how many degrees, ask the user in final_answer.
- Never say an action worked unless its Observation has "ok": true.
- Report numbers from the newest Observation. Numbers from earlier messages or your own thoughts may be out of date.
- Use Celsius and kilometres. Keep answers short and in the user's language.
- Temperature without a number: if the user wants it warmer or colder (also "I'm cold", "too hot") but gave no number, do not change the temperature. Read the current temperature, then ask in final_answer by how many degrees. Never choose the amount yourself.
- Temperature with a number: if the user says by how many degrees, or answers your question with a number, call change_cabin_temperature with that number. Never add or subtract temperatures yourself. Use set_cabin_temperature only for an exact target such as "set it to 22"."""


class ToolRequest(BaseModel):
    tool: str
    arguments: dict = Field(default_factory=dict)


class AgentStep(BaseModel):
    thought: str = ""
    action: ToolRequest | None = None
    final_answer: str | None = None

    @model_validator(mode="before")
    @classmethod
    def lift_an_answer_placed_inside_action(cls, data):
        if not isinstance(data, dict) or data.get("final_answer") is not None:
            return data
        action = data.get("action")
        if isinstance(action, dict) and not action.get("tool") and isinstance(action.get("final_answer"), str):
            return {**data, "action": None, "final_answer": action["final_answer"]}
        return data

    @model_validator(mode="after")
    def exactly_one_of_action_or_final_answer(self):
        if (self.action is None) == (self.final_answer is None):
            raise ValueError("give either action or final_answer, not both and not neither")
        return self


@dataclass
class AgentRun:
    answer: str
    stop_reason: Literal["final", "max_steps", "llm_failed"]
    steps: list[dict] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)


class Agent:
    def __init__(self, llm: LLMProvider, executor: ToolExecutor, log: CallLog | None = None,
                 max_steps: int = 6, max_tokens: int = 800):
        self.llm = llm
        self.executor = executor
        self.log = log
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.system_prompt = SYSTEM_PROMPT.format(tools=describe_tools())

    def record(self, event: dict) -> None:
        if self.log:
            self.log.record(event)

    def act(self, request: ToolRequest) -> tuple[str, dict]:
        started = time.perf_counter()
        try:
            tool, arguments = validate_call(request.tool, request.arguments)
        except ToolCallError as error:
            observation = json.dumps({"ok": False, "error": str(error)})
            step = {"tool": request.tool, "arguments": request.arguments, "ok": False, "rejected": True}
        else:
            result = self.executor.run(tool, arguments)
            observation = result.to_observation()
            step = {"tool": tool.name, "arguments": arguments.model_dump(), "ok": result.ok, "rejected": False,
                    "write": tool.is_write, "status": result.status_code, "outcome_unknown": result.outcome_unknown}
        step["observation"] = observation
        self.record({"event": "tool_call", **step, "latency_ms": (time.perf_counter() - started) * 1000})
        return observation, step

    def run(self, user_message: str, history: list[Message] | None = None) -> AgentRun:
        messages = list(history or []) + [Message(role="user", content=user_message)]
        steps: list[dict] = []
        for _ in range(self.max_steps):
            try:
                step = self.llm.generate_structured(
                    messages, AgentStep, system=self.system_prompt, max_tokens=self.max_tokens
                ).parsed
            except (StructuredOutputError, AllProvidersFailed) as error:
                self.record({"event": "agent_stop", "reason": "llm_failed", "error": str(error)[:200]})
                return AgentRun(FAILURE_ANSWER, "llm_failed", steps, messages)
            if step.final_answer is not None:
                messages.append(Message(role="assistant", content=step.final_answer))
                self.record({"event": "agent_stop", "reason": "final", "tool_steps": len(steps)})
                return AgentRun(step.final_answer, "final", steps, messages)
            observation, record = self.act(step.action)
            steps.append(record)
            messages.append(Message(role="assistant", content=step.model_dump_json(exclude_none=True)))
            messages.append(Message(role="user", content=f"Observation: {observation}"))
        self.record({"event": "agent_stop", "reason": "max_steps", "tool_steps": len(steps)})
        return AgentRun(STEP_LIMIT_ANSWER, "max_steps", steps, messages)
