"""Готовый клиент челленджа. Агент настраивается в agent.py."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from agent import build_agent
from agent_logging import BudgetTracker, TaskLogger
from local_tools.registry import (
    SERVER_PREFERRED_TOOLS,
    SERVER_TOOL_ALIASES,
    build_local_tool_for_server_spec,
    get_fallback_local_tools,
    is_local_server_tool,
)

RUN_FILE = Path(".run.json")


def unwrap_result(value):
    if isinstance(value, str) and value.startswith("{"):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict) and "result" in parsed:
                return parsed["result"]
        except json.JSONDecodeError:
            pass
    return value


def make_tools(client, task, budget: BudgetTracker):
    server_tool_names = set()
    covered_keys = set()
    tools = []

    for spec in task["tools"]:
        name = spec["name"]
        if is_local_server_tool(name):
            covered_keys.add(SERVER_TOOL_ALIASES[name])
            if name not in SERVER_PREFERRED_TOOLS:
                tools.append(build_local_tool_for_server_spec(spec))
                continue

        server_tool_names.add(name)

        def call(_spec=spec, **arguments):
            response = client.post(
                f"/sessions/{task['session_id']}/call",
                json={
                    "app": _spec["app"],
                    "api": _spec["api"],
                    "arguments": arguments,
                },
            )
            if response.status_code == 409 and response.json().get("detail") == (
                "Tool budget exhausted; finish the task"
            ):
                return "Server tool budget exhausted. Give the final answer from existing results."
            response.raise_for_status()
            return unwrap_result(response.json()["result"])

        tools.append(
            StructuredTool.from_function(
                func=call,
                name=name,
                description=spec["description"],
                args_schema=spec["parameters"],
            )
        )

    tools.extend(get_fallback_local_tools(covered_keys))
    return tools, server_tool_names


def next_task(client, run_id):
    for attempt in range(13):
        response = client.post(f"/runs/{run_id}/next")
        if response.status_code != 429 or attempt == 12:
            response.raise_for_status()
            return response.json()
        time.sleep(5)


def submit(client, run_id):
    client.post(f"/runs/{run_id}/submit").raise_for_status()
    print("Прогон сдан. Рейтинг:", client.base_url)


def run(client, run_id, model, limit=None, log_dir: Path | None = Path("logs")):
    run_info = client.get(f"/runs/{run_id}")
    run_info.raise_for_status()
    if run_info.json()["submitted_at"]:
        print("Прогон уже сдан. Для новой попытки добавьте --new.")
        return
    completed = 0
    while limit is None or completed < limit:
        task = next_task(client, run_id)
        if task["done"]:
            submit(client, run_id)
            return
        budget = BudgetTracker(limit=10)
        tools, server_tool_names = make_tools(client, task, budget)
        logger = TaskLogger(
            log_dir=log_dir,
            run_id=run_id,
            task_id=task["task_id"],
            session_id=task["session_id"],
            instruction=task["instruction"],
            server_tools=[t.name for t in tools if t.name in server_tool_names],
            local_tools=[t.name for t in tools if t.name not in server_tool_names],
            tool_specs=task["tools"],
        )
        agent = build_agent(
            model,
            tools,
            budget=budget,
            server_tool_names=server_tool_names,
            logger=logger,
        )
        started = time.monotonic()
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": task["instruction"]}]},
                config={"recursion_limit": 50},
            )
            last = result["messages"][-1]
            answer = (
                last.text.strip()
                if isinstance(last, AIMessage) and not last.tool_calls
                else None
            )
            finish_response = client.post(
                f"/sessions/{task['session_id']}/finish", json={"answer": answer}
            )
            finish_response.raise_for_status()
            score = finish_response.json()
        except Exception as exc:
            logger.log_error("task_execution", exc)
            raise
        elapsed = round(time.monotonic() - started, 2)
        logger.log(
            "task_end",
            answer=answer,
            success=score["success"],
            server_calls=budget.used,
            local_calls=budget.local_calls,
            model_calls=logger.model_calls,
            elapsed_seconds=elapsed,
        )
        completed += 1
        status = "решена" if score["success"] else "не решена"
        print(
            f"{task['task_id']}: {status} | answer={answer!r} | "
            f"server={budget.used}/10 local={budget.local_calls} "
            f"model={logger.model_calls} time={elapsed}s",
            flush=True,
        )
    print("Прогон сохранён. Запустите скрипт без --limit, чтобы продолжить.")


class _ReplayResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


class ReplayClient:
    """Serves a recorded task and its recorded server tool responses without network access."""

    base_url = "replay://offline"

    def __init__(self, log_path: Path):
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        start = next(r for r in records if r["event"] == "task_start")
        self.task = {
            "task_id": start["task_id"],
            "session_id": start["session_id"],
            "instruction": start["instruction"],
            "tools": start["tool_specs"],
            "done": False,
        }
        self.server_results = [
            r for r in records if r["event"] == "tool_call" and r["origin"] == "server"
        ]
        self.last_answer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, path):
        return _ReplayResponse({"submitted_at": None})

    def post(self, path, json=None):
        if path.endswith("/next"):
            task, self.task = self.task, {"done": True}
            return _ReplayResponse(task)
        if path.endswith("/call"):
            if not self.server_results:
                return _ReplayResponse({"result": "No recorded server responses left"})
            recorded = self.server_results.pop(0)
            return _ReplayResponse({"result": recorded["result"]})
        if path.endswith("/finish"):
            self.last_answer = json.get("answer")
            print(f"Replay final answer: {self.last_answer!r}")
            return _ReplayResponse({"success": True, "replayed": True})
        return _ReplayResponse({})


def main():
    parser = argparse.ArgumentParser(description="Запуск и сдача агента")
    parser.add_argument("--limit", type=int, help="Сколько задач выполнить за этот запуск")
    parser.add_argument("--log-dir", default="logs", help="Папка для JSONL-логов выполнения")
    parser.add_argument(
        "--replay",
        type=Path,
        help="Повторить задачу из JSONL-лога без обращений к серверу челленджа",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--new", action="store_true", help="Начать новый прогон")
    actions.add_argument("--submit", action="store_true", help="Сдать текущий прогон")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.submit):
        parser.error("--limit должен быть положительным и используется только при запуске")
    if args.replay and args.submit:
        parser.error("--replay нельзя использовать вместе с --submit")

    load_dotenv()
    url = os.getenv("CHALLENGE_URL", "http://localhost:8000").rstrip("/")
    key = os.getenv("CHALLENGE_KEY")
    openai_url = "https://api.openai.com/v1"
    model_url = os.getenv("LLM_BASE_URL", openai_url).rstrip("/")
    official_openai = model_url == openai_url
    model_name = os.getenv("LLM_MODEL") or ("gpt-6-luna" if official_openai else None)
    model_key = os.getenv("LLM_API_KEY") or (
        os.getenv("OPENAI_API_KEY") if official_openai else "local"
    )
    if not key and not args.replay:
        parser.error("Укажите CHALLENGE_KEY в .env")
    if not args.submit and (not model_name or not model_key):
        parser.error("Укажите OPENAI_API_KEY или настройки своей модели в .env")

    try:
        model = ChatOpenAI(
            model=model_name,
            base_url=model_url,
            api_key=model_key,
            timeout=120,
            max_retries=3,
            max_completion_tokens=512 if official_openai and model_name == "gpt-6-luna" else None,
        ) if not args.submit else None

        if args.replay:
            with ReplayClient(args.replay) as replay_client:
                run(replay_client, "replay", model, limit=1, log_dir=None)
            return

        with httpx.Client(
            base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=150
        ) as client:
            saved = json.loads(RUN_FILE.read_text()) if RUN_FILE.exists() and not args.new else {}
            if saved and saved["url"] != url:
                parser.error("Адрес сервера изменился. Для нового прогона добавьте --new.")
            run_id = saved.get("id")
            if args.submit:
                if not run_id:
                    parser.error("Сначала запустите прогон")
                submit(client, run_id)
                return
            if not run_id:
                student = {"full_name": input("ФИО: "), "group": input("Группа: ")}
                run_id = client.post("/runs", json=student).raise_for_status().json()["id"]
                temporary = RUN_FILE.with_suffix(".tmp")
                temporary.write_text(json.dumps({"url": url, "id": run_id}))
                temporary.replace(RUN_FILE)
            print("Прогон:", run_id, flush=True)
            run(client, run_id, model, args.limit, log_dir=Path(args.log_dir))
    except httpx.HTTPStatusError as error:
        response = error.response
        try:
            detail = response.json().get("detail", "")
        except ValueError:
            detail = ""
        parser.exit(1, f"Ошибка сервера челленджа HTTP {response.status_code}. {detail}\n")
    except (httpx.RequestError, OpenAIError) as error:
        parser.exit(1, f"Ошибка соединения или модели ({type(error).__name__}). Проверьте .env.\n")


if __name__ == "__main__":
    main()
