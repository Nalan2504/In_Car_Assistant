import json
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from agent.confirmation import CANCELLED_ANSWER, PendingAction, read_reply
from agent.executor import ToolExecutor
from agent.tools import Tool, ToolCallError, describe_tools, validate_call
from agent.vehicle_client import ToolResult
from llm.base import LLMProvider, StructuredOutputError
from llm.call_log import CallLog
from llm.resilient import AllProvidersFailed
from llm.types import Message

FAILURE_ANSWER = "Sorry, I could not process that request. Please try again."
ALREADY_DONE = json.dumps({"ok": False, "error": "this exact action was already done for this request; do not repeat it, give the final answer"})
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
- unlock_doors, start_charging, stop_charging: when the user asks for one of these, call the tool directly. Do not ask for confirmation yourself. The app asks the user and runs it only after their own yes.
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
    stop_reason: Literal["final", "needs_confirmation", "max_steps", "llm_failed"]
    steps: list[dict] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    pending: PendingAction | None = None


def outcome_text(tool: Tool, result: ToolResult) -> str:
    action = tool.name.replace("_", " ")
    if result.ok:
        return f"Done: {action}."
    if result.outcome_unknown:
        return f"I could not check whether this worked: {action}. Please check the car."
    return f"This did not work: {action} ({result.error})."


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

    def execute(self, tool: Tool, arguments: BaseModel, confirmed: bool = False) -> tuple[ToolResult, dict]:
        started = time.perf_counter()
        result = self.executor.run(tool, arguments, confirmed=confirmed)
        step = {"tool": tool.name, "arguments": arguments.model_dump(), "ok": result.ok, "rejected": False,
                "write": tool.is_write, "status": result.status_code, "outcome_unknown": result.outcome_unknown,
                "confirmed": confirmed, "observation": result.to_observation()}
        self.record({"event": "tool_call", **step, "latency_ms": (time.perf_counter() - started) * 1000})
        return result, step

    def run(self, user_message: str, history: list[Message] | None = None,
            pending: PendingAction | None = None) -> AgentRun:
        messages = list(history or []) + [Message(role="user", content=user_message)]
        steps: list[dict] = []
        outcomes: list[str] = []
        done: list[tuple[str, dict]] = []

        def stop(answer: str, reason: str, pending: PendingAction | None = None, **details) -> AgentRun:
            messages.append(Message(role="assistant", content=answer))
            self.record({"event": "agent_stop", "reason": reason, "tool_steps": len(steps), **details})
            return AgentRun(answer, reason, steps, messages, pending)

        def fail(answer: str, reason: str, **details) -> AgentRun:
            if outcomes:
                answer = " ".join([*outcomes, "Then something went wrong, so please check the car."])
            return stop(answer, reason, **details)

        def act(tool: Tool, arguments: BaseModel, confirmed: bool = False) -> dict:
            result, record = self.execute(tool, arguments, confirmed)
            if tool.is_write and (result.ok or result.outcome_unknown or confirmed):
                outcomes.append(outcome_text(tool, result))
            if tool.is_write and result.ok:
                done.append((tool.name, record["arguments"]))
            return record

        def observe(step: AgentStep, observation: str) -> None:
            messages.append(Message(role="assistant", content=step.model_dump_json(exclude_none=True)))
            messages.append(Message(role="user", content=f"Observation: {observation}"))

        reply = read_reply(user_message) if pending and not pending.expired() else None
        if reply == "no":
            return stop(CANCELLED_ANSWER, "final")
        if reply == "yes":
            record = act(pending.tool, pending.arguments, confirmed=True)
            steps.append(record)
            request = ToolRequest(tool=pending.tool.name, arguments=pending.arguments.model_dump())
            observe(AgentStep(thought="The user confirmed.", action=request), record["observation"])

        for _ in range(self.max_steps):
            try:
                step = self.llm.generate_structured(
                    messages, AgentStep, system=self.system_prompt, max_tokens=self.max_tokens
                ).parsed
            except (StructuredOutputError, AllProvidersFailed) as error:
                return fail(FAILURE_ANSWER, "llm_failed", error=str(error)[:200])
            if step.final_answer is not None:
                return stop(step.final_answer, "final")
            try:
                tool, arguments = validate_call(step.action.tool, step.action.arguments)
            except ToolCallError as error:
                observation = json.dumps({"ok": False, "error": str(error)})
                record = {"tool": step.action.tool, "arguments": step.action.arguments, "ok": False,
                          "rejected": True, "observation": observation}
                self.record({"event": "tool_call", **record, "latency_ms": 0.0})
            else:
                if (tool.name, arguments.model_dump()) in done:
                    record = {"tool": tool.name, "arguments": arguments.model_dump(), "ok": False,
                              "rejected": True, "observation": ALREADY_DONE}
                    self.record({"event": "tool_call", **record, "latency_ms": 0.0})
                elif tool.needs_confirmation:
                    steps.append({"tool": tool.name, "arguments": arguments.model_dump(), "ok": False,
                                  "rejected": False, "awaiting_confirmation": True})
                    question = PendingAction.create(tool, arguments)
                    return stop(question.question, "needs_confirmation", question, tool=tool.name)
                else:
                    record = act(tool, arguments)
            steps.append(record)
            observe(step, record["observation"])
        return fail(STEP_LIMIT_ANSWER, "max_steps")
