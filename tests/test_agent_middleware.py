import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_logging import (
    AgentObservabilityMiddleware,
    BudgetTracker,
    TaskLogger,
    build_budget_reminder,
)
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest


def test_budget_reminder_thresholds():
    budget = BudgetTracker(limit=10)
    budget.used = 6
    assert "4/10" in build_budget_reminder(budget)
    assert "BUDGET WARNING" in build_budget_reminder(budget, warn_threshold=4)
    budget.used = 10
    reminder = build_budget_reminder(budget)
    assert "BUDGET EXHAUSTED" in reminder
    assert "0/10" in reminder


def test_middleware_blocks_exhausted_server_calls_and_logs(tmp_path: Path):
    budget = BudgetTracker(limit=1)
    logger = TaskLogger(
        log_dir=tmp_path,
        run_id="run-test",
        task_id="task-001",
        session_id="sess-1",
        instruction="What is the initial?",
        server_tools=["composer_lookup"],
        local_tools=["first_letter_extractor"],
    )
    middleware = AgentObservabilityMiddleware(
        budget=budget,
        server_tool_names={"composer_lookup"},
        logger=logger,
    )

    request = ModelRequest(
        model=None,
        messages=[HumanMessage(content="hi")],
        system_message=SystemMessage(content="Base prompt"),
    )
    response = middleware.wrap_model_call(
        request,
        lambda req: ModelResponse(result=[AIMessage(content="ok")]),
    )
    assert response.result[0].content == "ok"

    budget.used = 1
    blocked = middleware.wrap_tool_call(
        type("Req", (), {"tool_call": {"name": "composer_lookup", "args": {"title": "X"}, "id": "c1"}})(),
        lambda req: ToolMessage(content="should not run", tool_call_id="c1"),
    )
    assert blocked.status == "error"
    assert budget.used == 1

    allowed = middleware.wrap_tool_call(
        type("Req", (), {"tool_call": {"name": "first_letter_extractor", "args": {"name": "Anna"}, "id": "c2"}})(),
        lambda req: ToolMessage(content="A", tool_call_id="c2"),
    )
    assert allowed.content == "A"
    assert budget.local_calls == 1

    log_file = tmp_path / "run-test" / "task-001.jsonl"
    events = [json.loads(line) for line in log_file.read_text().splitlines()]
    event_types = [e["event"] for e in events]
    assert "task_start" in event_types
    assert "model_call" in event_types
    assert "tool_call_blocked" in event_types
    assert "tool_call" in event_types


def test_wrap_tool_call_infers_nondecreasing_mode_from_state_question():
    question = (
        "What is the longest run of adjacent letters in nondecreasing alphabetical order "
        "in Edith? Use the first run in case of a tie."
    )
    budget = BudgetTracker(limit=10)
    middleware = AgentObservabilityMiddleware(budget=budget, server_tool_names=set())
    captured = {}

    def handler(req):
        captured.update(req.tool_call["args"])
        assert req.tool_call["args"]["mode"] == "nondecreasing"
        return ToolMessage(content="dit", tool_call_id=req.tool_call["id"], status="success")

    tool_request = ToolCallRequest(
        tool_call={
            "name": "longest_alphabetical_substring",
            "args": {"input_string": "Edith", "output_format": "substring"},
            "id": "t1",
            "type": "tool_call",
        },
        tool=None,
        state={"messages": [HumanMessage(content=question)]},
        runtime=None,
    )
    result = middleware.wrap_tool_call(tool_request, handler)
    assert result.content == "dit"
    assert captured["mode"] == "nondecreasing"
    assert budget.local_calls == 1
    assert budget.used == 0


def test_repeat_miss_guard_blocks_semantic_duplicates_and_warns(tmp_path: Path):
    budget = BudgetTracker(limit=10)
    logger = TaskLogger(
        log_dir=tmp_path,
        run_id="r",
        task_id="t",
        session_id="s",
        instruction="Sponsor question",
        server_tools=["sponsorship_query"],
        local_tools=[],
    )
    middleware = AgentObservabilityMiddleware(
        budget=budget,
        server_tool_names={"sponsorship_query"},
        logger=logger,
    )
    calls = []

    def handler(req):
        calls.append(req.tool_call["args"])
        return ToolMessage(
            content="Sponsor information not available for the specified criteria.",
            tool_call_id=req.tool_call["id"],
            status="success",
        )

    def req(args, cid):
        return ToolCallRequest(
            tool_call={"name": "sponsorship_query", "args": args, "id": cid, "type": "tool_call"},
            tool=None,
            state={},
            runtime=None,
        )

    r1 = middleware.wrap_tool_call(
        req(
            {
                "event_name": ["NCL"],
                "sport_type": "NCL",
                "data_source": {"primary_source": "official"},
                "output_format": "json",
            },
            "1",
        ),
        handler,
    )
    assert "LOOKUP MISS GUARD" not in r1.content
    r2 = middleware.wrap_tool_call(
        req({"event_name": ["NCL"], "sport_type": "NFL", "output_format": "text"}, "2"), handler
    )
    assert "LOOKUP MISS GUARD" in r2.content
    assert budget.used == 2
    assert len(calls) == 2

    r3 = middleware.wrap_tool_call(
        req(
            {
                "event_name": ["NCL"],
                "sport_type": "NCL",
                "data_source": {"primary_source": "official"},
                "output_format": "xml",
            },
            "3",
        ),
        handler,
    )
    assert r3.status == "error"
    assert "No server budget was spent" in r3.content
    assert budget.used == 2
    assert len(calls) == 2

    events = [json.loads(line) for line in logger.path.read_text().splitlines()]
    assert any(
        e["event"] == "tool_call_blocked" and e["reason"] == "repeat_miss" for e in events
    )


def test_model_call_limit_forces_tools_free_final_answer():
    budget = BudgetTracker(limit=10)
    middleware = AgentObservabilityMiddleware(
        budget=budget, server_tool_names=set(), model_call_limit=2
    )
    seen_tools = []

    def handler(req):
        seen_tools.append(list(req.tools))
        if req.tools:
            return ModelResponse(
                result=[
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "x", "args": {}, "id": "tc", "type": "tool_call"}],
                    )
                ]
            )
        return ModelResponse(result=[AIMessage(content="42")])

    dummy_tool = {"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}
    request = ModelRequest(
        model=None,
        messages=[HumanMessage(content="What number?")],
        system_message=SystemMessage(content="Base"),
        tools=[dummy_tool],
    )
    middleware.wrap_model_call(request, handler)
    middleware.wrap_model_call(request, handler)
    final = middleware.wrap_model_call(request, handler)
    assert final.result[0].content == "42"
    assert not final.result[0].tool_calls
    assert seen_tools[0] and seen_tools[1]
    assert seen_tools[-1] == []


def test_persistent_unknown_gets_best_guess_without_unknown_final():
    budget = BudgetTracker(limit=10)
    middleware = AgentObservabilityMiddleware(
        budget=budget,
        server_tool_names=set(),
        model_call_limit=10,
        max_unknown_retries=1,
    )
    calls = []

    def handler(req):
        calls.append(req)
        return ModelResponse(result=[AIMessage(content="Unknown")])

    request = ModelRequest(
        model=None,
        messages=[HumanMessage(content="How many letters?")],
        system_message=SystemMessage(content="Base"),
        tools=[],
    )
    result = middleware.wrap_model_call(request, handler)
    assert result.result[0].content == "0"
    assert len(calls) == 3
