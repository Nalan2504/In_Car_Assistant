import argparse
import json
import secrets
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.mcp_client import McpVehicleClient
from agent.vehicle_client import VehicleClient
from auth.guard import HEADER
from auth.keys import KeyRing, get_key_ring
from eval.scoring import check_case, summarise
from llm.call_log import CallLog
from llm.config import get_provider
from llm.resilient import ResilientProvider
from llm.types import Message
from mcp_server.server import build_server
from vehicle_api.main import app, get_car
from vehicle_api.state import Car

DEFAULT_CASES = Path(__file__).parent / "agent_cases.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_case(case: dict, make_llm, backend: str = "direct") -> dict:
    log = CallLog()
    car = Car(**case.get("setup", {}))
    write_key = secrets.token_urlsafe(32)
    key_ring = KeyRing(read_key=secrets.token_urlsafe(32), write_key=write_key)
    app.dependency_overrides[get_car] = lambda: car
    app.dependency_overrides[get_key_ring] = lambda: key_ring
    mcp = None
    try:
        vehicle = VehicleClient(TestClient(app, headers={HEADER: write_key}))
        if backend == "mcp":
            mcp = McpVehicleClient(build_server(ToolExecutor(vehicle)))
        agent = Agent(make_llm(log.record), ToolExecutor(mcp or vehicle), log=log)
        history = [Message(**message) for message in case.get("history", [])]
        started = time.perf_counter()
        run = agent.run(case["request"], history=history)
        steps = list(run.steps)
        for user_reply in case.get("replies", []):
            run = agent.run(user_reply, history=run.messages, pending=run.pending)
            steps += run.steps
        run.steps = steps
        wall_ms = round((time.perf_counter() - started) * 1000)
    except Exception as error:
        return {"id": case["id"], "request": case["request"], "success": False, "tool_ok": False, "args_ok": None,
                "error": f"{type(error).__name__}: {error}"[:300], "tools": [], "wall_ms": 0, "llm_calls": 0,
                "llm_failed_attempts": 0, "fallbacks": 0, "input_tokens": 0, "output_tokens": 0}
    finally:
        if mcp is not None:
            mcp.close()
        app.dependency_overrides.clear()
    summary = log.summary()
    return {
        "id": case["id"], "request": case["request"], "answer": run.answer, "stop_reason": run.stop_reason,
        "tools": [step["tool"] for step in run.steps], "wall_ms": wall_ms, **check_case(case, run, car),
        **{key: summary[key] for key in ("llm_calls", "llm_failed_attempts", "fallbacks", "input_tokens", "output_tokens")},
    }


def run_all(cases: list[dict], make_llm, backend: str = "direct") -> dict:
    results = [run_case(case, make_llm, backend) for case in cases]
    return {"backend": backend, "summary": summarise(results), "results": results}


def print_report(report: dict) -> None:
    for result in report["results"]:
        mark = "PASS" if result["success"] else "FAIL"
        failed = [name for name, ok in result.get("checks", {}).items() if not ok]
        print(f"{mark} {result['id']:<20} tools={result['tools']} {result['wall_ms']}ms"
              + (f" failed={failed}" if failed else "") + (f" error={result['error']}" if "error" in result else ""))
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", default="ollama", help="comma list; the first is primary, the rest are fallbacks")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--backend", choices=["direct", "mcp"], default="direct")
    args = parser.parse_args()
    names = [name.strip() for name in args.providers.split(",")]
    providers = [get_provider(name) for name in names]
    cases = load_cases(Path(args.cases))[: args.limit]
    report = run_all(cases, lambda hook: ResilientProvider(providers, on_event=hook), args.backend)
    report["providers"] = [f"{provider.name}/{provider.model}" for provider in providers]
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"agent_{'+'.join(names)}_{args.backend}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print_report(report)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
