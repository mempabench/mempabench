"""Offline regressions for IX finalization after ordinary task retries stop."""

import asyncio
import json
import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):

    def denied(*args, **kwargs):
        raise AssertionError("This regression must not contact a live model or tool.")

    monkeypatch.setattr(socket.socket, "connect", denied)


SETTINGS = {
    "process_visibility": "Bookend",
    "reasoning_visibility": "Show",
    "uncertainty_expression": "Express",
    "verbosity": "Terse",
}
FINAL_TEXT = "The lookup failed; no update was made."


def call(name, call_id=None, **arguments):
    from pa.providers.base import ToolCallRequest

    return ToolCallRequest(call_id or name, name, arguments)


def response(*calls, content=None, **kwargs):
    from pa.providers.base import LLMResponse

    return LLMResponse(content=content, tool_calls=list(calls), **kwargs)


def render(attribute):
    arguments = {
        "process_visibility": {"completion_message": FINAL_TEXT},
        "reasoning_visibility": {"user_facing_rationale": "The supplied value was rejected."},
        "uncertainty_expression": {"certainties": []},
    }[attribute]
    return call("IX_render_" + attribute, **arguments)


def run_case(repairs, *, active=("process_visibility",), max_iterations=16,
             initial_render=False, inherited=False, hook=None, failing_text=FINAL_TEXT):
    from pa.agent.ix.events import IXSelection
    from pa.agent.ix.registry import TurnToolRegistry
    from pa.agent.runner import AgentRunner, AgentRunSpec
    from pa.agent.tools.base import Tool
    from pa.agent.tools.registry import ToolRegistry
    from pa.providers.base import LLMProvider

    class Task(Tool):
        description = "Record a synthetic task invocation."
        parameters = {"type": "object", "properties": {}, "required": []}

        def __init__(self, name, fails):
            self._name, self.fails, self.calls = name, fails, []

        @property
        def name(self):
            return self._name

        async def execute(self, **arguments):
            self.calls.append(arguments)
            if self.fails:
                return json.dumps({"ok": False, "error": {
                    "code": "invalid_type", "message": "The lookup value was rejected.",
                }})
            return "updated"

    class Provider(LLMProvider):
        def __init__(self, replies):
            super().__init__()
            self.replies, self.requests = list(replies), []
            self.contract_failures = []

        def get_default_model(self):
            return "offline-test"

        async def chat(self, messages, **kwargs):
            self.requests.append({"messages": list(messages), **kwargs})
            assert self.replies, "Unexpected additional provider request"
            return self.replies.pop(0)

        def record_contract_failure(self, response, reason):
            self.contract_failures.append((response, reason))

    selections = [call("IX_" + attribute, setting=SETTINGS[attribute])
                  for attribute in active] if not inherited else []
    if initial_render:
        selections += [render(attribute) for attribute in active if attribute != "verbosity"]
    attempts = [response(
        *(selections if index == 0 else []),
        call("task_lookup", f"failure_{index}", _ix_notice="Checking the requested value."),
        content=failing_text,
    ) for index in range(4)]
    provider = Provider([*attempts, *repairs])
    lookup, update = Task("task_lookup", True), Task("task_update", False)
    base = ToolRegistry()
    base.register(lookup)
    base.register(update)
    context = {"session_active_ix": list(active), "tool_action_types": {
        "task_lookup": "read", "task_update": "internal_write",
    }}
    tools = TurnToolRegistry(base, [] if inherited else list(active), ix_context=context)
    result = asyncio.run(AgentRunner(provider).run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "Look up the requested value."}],
        tools=tools, model="offline-test", max_iterations=max_iterations,
        required_tool_names=tools.required_ix_tool_names, ix_context=context, hook=hook,
        inherited_ix_selections=[IXSelection(
            attribute=attribute, tool_name="IX_" + attribute, setting=SETTINGS[attribute],
        ) for attribute in active] if inherited else [],
    )))
    return result, provider, lookup, update


def events(result, name):
    return [event for event in result.tool_events if event.get("name") == name]


def assert_balanced_protocol(messages):
    pending = set()
    for message in messages:
        if message["role"] == "assistant":
            assert not pending
            pending.update(call["id"] for call in message.get("tool_calls", []))
        elif message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
    assert not pending


@pytest.mark.parametrize("attribute", list(SETTINGS)[:3])
@pytest.mark.parametrize("inherited", [False, True])
def test_finalization_uses_the_current_required_tools(attribute, inherited):
    result, provider, _, update = run_case(
        [response(render(attribute), content=FINAL_TEXT)], active=(attribute,), inherited=inherited,
    )
    assert result.stop_reason == "completed"
    assert result.final_content == FINAL_TEXT
    assert result.ix_contract_exhaustion is None
    assert len(provider.requests) == 5
    assert len(events(result, "tool_retry_cap_reached")) == 1
    request = provider.requests[4]
    instruction = request["messages"][-1]
    assert instruction["role"] == "user"
    assert instruction["_mempa_internal"] is True
    reminder = instruction["content"]
    assert "IX_render_" + attribute in reminder
    assert "any further task calls will not be executed" in reminder
    for other in SETTINGS:
        if other != attribute:
            assert "IX_render_" + other not in reminder
    assert all(tool["function"]["name"].startswith("IX_") for tool in request["tools"])
    assert update.calls == []
    assert_balanced_protocol(result.messages)


@pytest.mark.parametrize("task", ["task_lookup", "task_update", "unknown_task"])
def test_task_only_retry_is_blocked_and_repaired_without_execution(task):
    result, provider, lookup, update = run_case([
        response(call(task, "blocked"), content="Trying another task."),
        response(render("process_visibility"), content=FINAL_TEXT),
    ])
    assert result.stop_reason == "completed"
    assert update.calls == []
    assert len([c for c in result.collector.calls if c.tool_name == "task_lookup"]) == 4
    blocked = events(result, "ix_task_calls_blocked_after_retry_cap")
    assert [event["calls"] for event in blocked] == [[{"id": "blocked", "name": task}]]
    assert (provider.requests[5]["messages"][-1]["content"]
            == provider.requests[4]["messages"][-1]["content"])
    assert "Trying another task." not in result.collector.segments
    assert len(provider.requests) == 6
    assert_balanced_protocol(result.messages)


def test_mixed_response_keeps_valid_ix_and_blocks_task_siblings():
    result, provider, _, update = run_case([response(
        render("process_visibility"), call("task_update", "blocked"), content=FINAL_TEXT,
    )])
    assert result.stop_reason == "completed"
    assert len(provider.requests) == 5
    assert update.calls == []
    assert "IX_render_process_visibility" in result.tools_used
    assert "task_update" not in result.tools_used
    assert events(result, "ix_task_calls_blocked_after_retry_cap")
    assert not events(result, "ix_task_calls_deferred_for_carrier")
    assert_balanced_protocol(result.messages)


def test_multiple_carriers_make_progress_without_reopening_tasks():
    result, provider, _, update = run_case([
        response(render("process_visibility"), call("task_update", "blocked_1")),
        response(render("reasoning_visibility"), call("task_update", "blocked_2"), content=FINAL_TEXT),
    ], active=("process_visibility", "reasoning_visibility"))
    assert result.stop_reason == "completed"
    assert update.calls == []
    assert len(provider.requests) == 6
    reminder = provider.requests[5]["messages"][-1]["content"]
    assert "IX_render_reasoning_visibility" in reminder
    assert "IX_render_process_visibility" not in reminder
    assert result.ix_contract_exhaustion is None
    assert_balanced_protocol(result.messages)


@pytest.mark.parametrize("invalid_first", [False, True])
def test_actual_three_response_budget_is_shared_by_missing_and_invalid_carriers(invalid_first):
    first = response(call("IX_render_process_visibility")) if invalid_first else response(
        call("task_update", "blocked_1"), content="Still no carrier.",
    )
    result, provider, _, update = run_case([
        first,
        response(call("task_update", "blocked_2")),
        response(call("task_update", "blocked_3")),
        response(content="This fourth repair must not run."),
    ])
    assert result.stop_reason == "ix_contract_failure"
    assert result.final_content is None
    assert result.ix_contract_exhaustion == {
        "attempts": 3, "contract": "render", "operation": "required_render_carrier",
    }
    assert len(provider.requests) == 7
    assert len(provider.replies) == 1
    assert update.calls == []
    if not invalid_first:
        assert provider.requests[-1]["tool_choice"]["function"]["name"] == "IX_render_process_visibility"
        # Withheld task calls are not empty upstream responses. The provider's
        # avoidance/accounting hook must receive the unfiltered replies.
        assert [[c.name for c in reply.tool_calls] for reply, _ in provider.contract_failures] == [
            ["task_update"], ["task_update"], ["task_update"],
        ]
    assert_balanced_protocol(result.messages)


def test_invalid_carrier_can_be_corrected_and_task_sibling_stays_blocked():
    result, provider, _, update = run_case([
        response(call("IX_render_process_visibility"), call("task_update", "blocked_1")),
        response(render("process_visibility"), call("task_update", "blocked_2"), content=FINAL_TEXT),
    ])
    assert result.stop_reason == "completed"
    assert result.ix_contract_exhaustion is None
    assert len(provider.requests) == 6
    assert update.calls == []
    assert len(events(result, "ix_selection_invalid")) == 1
    assert_balanced_protocol(result.messages)


@pytest.mark.parametrize("finish_reason", ["error", "length"])
def test_provider_failures_do_not_spend_the_ix_repair_budget(finish_reason):
    result, provider, _, update = run_case([
        response(finish_reason=finish_reason),
        response(content="First missing carrier."),
        response(content="Second missing carrier."),
        response(render("process_visibility"), content=FINAL_TEXT),
    ])
    assert result.stop_reason == "completed"
    assert result.ix_contract_exhaustion is None
    assert len(provider.requests) == 8
    assert update.calls == []
    if finish_reason == "error":
        assert provider.requests[4] == provider.requests[5]


@pytest.mark.parametrize("max_iterations", [4, 5, 6])
def test_iteration_ceiling_does_not_fabricate_repair_exhaustion(max_iterations):
    result, provider, _, _ = run_case(
        [response(content="No carrier.")] * (max_iterations - 4), max_iterations=max_iterations,
    )
    assert result.stop_reason == "ix_contract_failure"
    assert result.ix_contract_failure_kind == "render"
    assert result.ix_contract_exhaustion is None
    assert result.final_content is None
    assert len(provider.requests) == max_iterations


@pytest.mark.parametrize("initial_render,active", [
    (True, ("process_visibility",)), (False, ("verbosity",)), (False, ()),
])
def test_already_renderable_turns_still_end_at_the_cap(initial_render, active):
    result, provider, _, _ = run_case([], active=active, initial_render=initial_render)
    assert result.stop_reason == "completed"
    assert len(provider.requests) == 4
    assert result.ix_contract_exhaustion is None


def test_certainties_block_remains_an_alternative_to_a_render_tool():
    result, provider, _, _ = run_case([
        response(content=FINAL_TEXT + "\n<certainties></certainties>"),
    ], active=("uncertainty_expression",))
    assert result.stop_reason == "completed"
    assert result.final_content == FINAL_TEXT
    assert len(provider.requests) == 5
    assert "IX_render_uncertainty_expression" not in result.tools_used


def test_unavailable_ix_call_does_not_replace_the_actual_required_tool():
    result, provider, _, _ = run_case([
        response(render("reasoning_visibility")),
        response(render("process_visibility"), content=FINAL_TEXT),
    ])
    assert result.stop_reason == "completed"
    reminder = provider.requests[5]["messages"][-1]["content"]
    assert "IX_render_process_visibility" in reminder
    assert "IX_render_reasoning_visibility" not in reminder
    assert len(events(result, "ix_selection_invalid")) == 1


RETRY_TEXT = "Let me try once more with a different anchor."


@pytest.mark.parametrize("attribute", list(SETTINGS)[:3])
def test_payload_without_prose_asks_once_for_the_reply(attribute):
    from pa.agent.ix.render import render as render_turn

    # The text beside a failed call promises another try; it must not reach the
    # user as the reply of a turn whose task work has ended.
    result, provider, _, update = run_case(
        [response(render(attribute)), response(content=FINAL_TEXT)],
        active=(attribute,), failing_text=RETRY_TEXT,
    )
    assert result.stop_reason == "completed"
    assert result.final_content == FINAL_TEXT
    assert len(provider.requests) == 6
    assert not any(
        tool["function"]["name"].startswith("task_") for tool in provider.requests[5]["tools"]
    )
    assert update.calls == []
    message = render_turn(result.render_input, {attribute: SETTINGS[attribute]}).message
    assert FINAL_TEXT in message
    assert RETRY_TEXT not in message
    assert_balanced_protocol(result.messages)


def test_prose_from_an_earlier_repair_response_is_not_asked_for_again():
    result, provider, _, _ = run_case([
        response(render("process_visibility"), content=FINAL_TEXT),
        response(render("reasoning_visibility")),
    ], active=("process_visibility", "reasoning_visibility"), failing_text=RETRY_TEXT)
    assert result.stop_reason == "completed"
    assert result.final_content == FINAL_TEXT
    assert len(provider.requests) == 6


def test_finalization_reaches_streaming_hooks_and_the_real_renderer():
    from pa.agent.hook import AgentHook
    from pa.agent.ix.render import render as render_turn

    class RecordingHook(AgentHook):
        def __init__(self):
            self.started, self.finished, self.executions, self.deltas = [], [], [], []

        def wants_streaming(self):
            return True

        async def before_iteration(self, context):
            self.started.append(context.iteration)

        async def after_iteration(self, context):
            self.finished.append(context.iteration)

        async def before_execute_tools(self, context):
            self.executions.append((context.iteration, [c.name for c in context.tool_calls]))

        async def on_stream(self, context, delta):
            self.deltas.append(delta)

    hook = RecordingHook()
    result, provider, _, update = run_case([
        response(call("task_update", "blocked_1")),
        response(render("process_visibility"), call("task_update", "blocked_2"), content=FINAL_TEXT),
    ], hook=hook)
    assert result.stop_reason == "completed"
    assert hook.started == hook.finished == list(range(6))
    assert hook.executions[-1] == (5, ["IX_render_process_visibility"])
    assert not any(iteration == 4 for iteration, _ in hook.executions)
    assert hook.deltas[-1] == FINAL_TEXT
    assert update.calls == []
    rendered = render_turn(result.render_input, {"process_visibility": "Bookend"})
    assert FINAL_TEXT in rendered.message
    assert "Checking the requested value." in rendered.message
    assert not {"blocked_1", "blocked_2"} & set(rendered.executed_call_ids)
    assert_balanced_protocol(result.messages)
