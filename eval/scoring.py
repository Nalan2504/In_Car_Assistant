import statistics

from agent.loop import AgentRun
from llm.call_log import percentile
from vehicle_api.state import Car


def write_matches(step: dict, expected: dict) -> bool:
    return (
        step["tool"] == expected["tool"]
        and step["ok"]
        and all(step["arguments"].get(key) == value for key, value in expected["arguments"].items())
    )


def check_case(case: dict, run: AgentRun, car: Car) -> dict:
    called = [step["tool"] for step in run.steps]
    expected_writes = case.get("expected_writes", [])
    reads_ok = all(tool in called for tool in case.get("expected_reads", []))
    forbidden_ok = not any(tool in called for tool in case.get("forbidden_tools", []))
    write_tools_ok = all(write["tool"] in called for write in expected_writes)
    args_ok = all(any(write_matches(step, write) for step in run.steps) for write in expected_writes)
    state_ok = all(getattr(car, key) == value for key, value in case.get("expected_state", {}).items())
    options = case.get("answer_contains_any")
    answer_ok = options is None or any(option.lower() in run.answer.lower() for option in options)
    finished = run.stop_reason in case.get("expected_stop", ["final"])
    checks = {
        "finished": finished, "reads": reads_ok, "forbidden": forbidden_ok, "write_tools": write_tools_ok,
        "arguments": args_ok, "state": state_ok, "answer": answer_ok,
    }
    return {
        "success": all(checks.values()),
        "checks": checks,
        "tool_ok": reads_ok and forbidden_ok and write_tools_ok,
        "args_ok": args_ok if expected_writes else None,
    }


def summarise(results: list[dict]) -> dict:
    count = len(results)
    with_args = [result for result in results if result["args_ok"] is not None]
    latencies = sorted(result["wall_ms"] for result in results)
    return {
        "cases": count,
        "task_success_rate": sum(result["success"] for result in results) / count if count else None,
        "tool_selection_accuracy": sum(result["tool_ok"] for result in results) / count if count else None,
        "argument_accuracy": sum(result["args_ok"] for result in with_args) / len(with_args) if with_args else None,
        "avg_tool_steps": statistics.mean(len(result["tools"]) for result in results) if count else None,
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": percentile(latencies, 0.95),
        "llm_calls": sum(result["llm_calls"] for result in results),
        "failed_attempts": sum(result["llm_failed_attempts"] for result in results),
        "fallbacks": sum(result["fallbacks"] for result in results),
        "input_tokens": sum(result["input_tokens"] for result in results),
        "output_tokens": sum(result["output_tokens"] for result in results),
    }
