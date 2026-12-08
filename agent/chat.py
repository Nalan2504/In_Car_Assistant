import os

from dotenv import load_dotenv

from agent.executor import ToolExecutor
from agent.loop import Agent
from agent.vehicle_client import VehicleClient
from auth.keys import WRITE_VAR
from llm.call_log import CallLog
from llm.config import get_provider
from llm.resilient import ResilientProvider

DEFAULT_API_URL = "http://127.0.0.1:8000"
HISTORY_LIMIT = 20
LOG_FILE = "logs/chat.jsonl"


def chat(agent: Agent, ask=input, show=print) -> None:
    history, pending = [], None
    while True:
        try:
            text = ask("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.lower() in {"exit", "quit"}:
            return
        if not text:
            continue
        run = agent.run(text, history=history, pending=pending)
        history, pending = run.messages[-HISTORY_LIMIT:], run.pending
        show(f"Car: {run.answer}")


def main() -> None:
    load_dotenv()
    vehicle = VehicleClient.for_url(os.environ.get("VEHICLE_API_URL", DEFAULT_API_URL), os.environ.get(WRITE_VAR, ""))
    print("Talk to your car. Type exit to stop.")
    log = CallLog(LOG_FILE)
    chat(Agent(ResilientProvider([get_provider()], on_event=log.record), ToolExecutor(vehicle), log=log))


if __name__ == "__main__":
    main()
