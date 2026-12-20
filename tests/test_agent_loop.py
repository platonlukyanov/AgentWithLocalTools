import json
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent import build_agent
from agent_logging import BudgetTracker, TaskLogger
from submit import ReplayClient, make_tools, run


class ToolFakeChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_routes_local_tools_and_logs(tmp_path: Path):
    task = {
        "task_id": "task-001",
        "session_id": "sess-1",
        "instruction": "What is the lowercase initial of the first name of the composer of X?",
        "tools": [
            {
                "name": "composer_lookup",
                "app": "music",
                "api": "lookup",
                "description": "Find composer",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            },
            {
                "name": "extract_first_name",
                "app": "util",
                "api": "first",
                "description": "Extract first name",
                "parameters": {
                    "type": "object",
                    "properties": {"full_name": {"type": "string"}},
                    "required": ["full_name"],
                },
            },
        ],
    }

    class FakeServer:
        def post(self, path, json=None):
            class Resp:
                status_code = 200

                def json(self):
                    return {"result": "Ada Lovelace"}

                def raise_for_status(self):
                    return None

            return Resp()

    budget = BudgetTracker(limit=10)
    tools, server_names = make_tools(FakeServer(), task, budget)
    logger = TaskLogger(
        log_dir=tmp_path,
        run_id="run-1",
        task_id=task["task_id"],
        session_id=task["session_id"],
        instruction=task["instruction"],
        server_tools=sorted(server_names),
        local_tools=["extract_first_name"],
        tool_specs=task["tools"],
    )
    model = ToolFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "composer_lookup", "args": {"title": "X"}, "id": "1", "type": "tool_call"},
                    {"name": "extract_first_name", "args": {"full_name": "Ada Lovelace"}, "id": "2", "type": "tool_call"},
                ],
            ),
            AIMessage(content="a"),
        ]
    )
    agent = build_agent(model, tools, budget=budget, server_tool_names=server_names, logger=logger)
    result = agent.invoke({"messages": [{"role": "user", "content": task["instruction"]}]})

    assert result["messages"][-1].content == "a"
    assert budget.used == 1
    assert budget.local_calls == 1

    log_path = tmp_path / "run-1" / "task-001.jsonl"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "event": "tool_call",
            "origin": "server",
            "tool": "composer_lookup",
            "arguments": {"title": "X"},
            "result": "Ada Lovelace",
        }) + "\n")

    replay_client = ReplayClient(log_path)
    replay_client.task["done"] = False
    resp = replay_client.post("/sessions/sess-1/call", json={"arguments": {"title": "X"}})
    assert resp.json()["result"] == "Ada Lovelace"


def test_distinct_combinations_runs_locally_without_duplicate():
    task = {
        "session_id": "sess-17",
        "tools": [
            {
                "name": "distinct_combinations",
                "app": "tools",
                "api": "distinct_combinations",
                "description": "Count combinations",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input_string": {"type": "string"},
                        "combination_length": {"type": "integer", "default": 2},
                        "output_format": {"type": "string", "default": "integer"},
                    },
                    "required": ["input_string"],
                },
            },
        ],
    }
    tools, server_names = make_tools(object(), task, BudgetTracker(limit=10))
    names = [t.name for t in tools]
    assert names.count("distinct_combinations") == 1
    assert "distinct_substrings" not in names
    assert "distinct_combinations" not in server_names

    comb_tool = next(t for t in tools if t.name == "distinct_combinations")
    assert comb_tool.invoke({"input_string": "Kira", "combination_length": 2}) == 6


def test_agent_solves_task_075_nondecreasing_without_mode_in_schema():
    question = (
        "What is the longest run of adjacent letters in nondecreasing alphabetical order "
        "in the first name of the spouse of the director of Girls of Timber Hall? "
        "Use the first run in case of a tie."
    )
    task = {
        "task_id": "task-075",
        "session_id": "sess-75",
        "instruction": question,
        "tools": [
            {
                "name": "longest_alphabetical_substring",
                "app": "tools",
                "api": "longest_alphabetical_substring",
                "description": "Find longest substring of consecutive letters in alphabetical order.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input_string": {"type": "string"},
                        "case_sensitive": {"type": "boolean", "default": False},
                        "output_format": {
                            "type": "string",
                            "enum": ["substring", "length", "details"],
                            "default": "substring",
                        },
                    },
                    "required": ["input_string"],
                },
            }
        ],
    }

    class NoServerCalls:
        def post(self, *args, **kwargs):
            raise AssertionError("No server tool calls expected")

    budget = BudgetTracker(limit=10)
    tools, server_names = make_tools(NoServerCalls(), task, budget)
    assert server_names == set()

    model = ToolFakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "longest_alphabetical_substring",
                        "args": {"input_string": "Edith", "output_format": "substring"},
                        "id": "t1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="dit"),
        ]
    )
    agent = build_agent(model, tools, budget=budget, server_tool_names=server_names)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    assert result["messages"][-1].content == "dit"
    assert budget.used == 0
    assert budget.local_calls == 1


def test_agent_retries_unknown_without_persisting_placeholder_to_state():
    task_tools = []
    model = ToolFakeChatModel(
        responses=[
            AIMessage(content="unknown"),
            AIMessage(content="sb"),
        ]
    )
    budget = BudgetTracker(limit=10)
    budget.used = 5
    agent = build_agent(model, task_tools, budget=budget)
    result = agent.invoke({"messages": [{"role": "user", "content": "Give lowercase initials"}]})
    assert result["messages"][-1].content == "sb"
    assert all(m.content != "unknown" for m in result["messages"] if isinstance(m, AIMessage))
