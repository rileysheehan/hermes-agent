"""A background review that answers after an over-limit memory refusal, with no successful write since,
loses that lesson. The stop gate nudges it once to condense and retry; every other turn ends as before.
Refusal results come from the real memory tool, so the gate is pinned to the store's actual shape."""

import json
import logging
from types import SimpleNamespace

import pytest

from agent.turn_stop_gates import _MEMORY_REFUSAL_NUDGE, apply_stop_gates
from session_rules.turns import _EPHEMERAL_SCAFFOLDING_FLAGS
from tools.memory_tool import memory_tool
from tools.memory_tool_store import MemoryStore

LESSON = "Wren: a site preview needs the branch deploy URL, not the main one; check it before posting."


@pytest.fixture
def full_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    s = MemoryStore(memory_char_limit=200, user_char_limit=200)
    s.add("memory", "stale fact one " * 6)
    s.add("memory", "stale fact two " * 5)
    return s


def _agent(origin="background_review", **extra):
    return SimpleNamespace(session_id="S", _current_task_id="t-S", _memory_write_origin=origin,
                           _interim_content_was_streamed=lambda _t: False,
                           _emit_interim_assistant_message=lambda _m: None,
                           _flush_messages_to_session_db=lambda *_a: None, **extra)


def _call(n, **kwargs):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{n}", "type": "function", "function": {"name": "memory", "arguments": json.dumps(kwargs)}}]}


def _result(n, content):
    return {"role": "tool", "tool_call_id": f"c{n}", "content": content}


def _turn(*rows, history=()):
    return [*history, {"role": "user", "content": "Review the conversation above…"}, *rows]


def _stop(agent, messages):
    final = {"role": "assistant", "content": "Nothing to save."}
    return final, apply_stop_gates(agent, final, final_response="Nothing to save.", messages=messages,
                                   conversation_history=[], pending_verification_response=None,
                                   pending_verification_response_previewed=False)


def _refusal(store):
    out = memory_tool(action="add", target="memory", content=LESSON, store=store)
    d = json.loads(out)
    assert d["success"] is False and "current_entries" in d and "usage" in d and not d.get("done"), d
    return out


def test_review_that_answers_after_a_refusal_gets_one_retry_nudge(full_store, caplog):
    agent = _agent()
    messages = _turn(_call(1, action="add", content=LESSON), _result(1, _refusal(full_store)))
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        final, verdict = _stop(agent, messages)
    assert verdict.continue_turn and verdict.final_response is None
    assert verdict.pending_verification_response == "Nothing to save."
    assert messages[-2] is final and final["_memory_refusal_synthetic"] is True
    nudge = messages[-1]
    assert nudge["role"] == "user" and nudge["content"] == _MEMORY_REFUSAL_NUDGE and nudge["_memory_refusal_synthetic"]
    assert "memory refusal stop-loop nudge issued" in caplog.text


def test_only_one_nudge_per_review(full_store):
    agent = _agent()
    messages = _turn(_call(1, action="add", content=LESSON), _result(1, _refusal(full_store)))
    assert _stop(agent, messages)[1].continue_turn
    _, again = _stop(agent, messages)
    assert not again.continue_turn and again.final_response == "Nothing to save."


def test_a_committed_retry_ends_the_turn(full_store):
    refused = _refusal(full_store)
    ops = [{"action": "remove", "old_text": "stale fact one"}, {"action": "add", "content": LESSON}]
    retried = memory_tool(operations=ops, target="memory", store=full_store)
    assert json.loads(retried)["success"] is True, retried
    messages = _turn(_call(1, action="add", content=LESSON), _result(1, refused),
                     _call(2, operations=ops), _result(2, retried))
    assert not _stop(_agent(), messages)[1].continue_turn


def test_a_retry_that_is_refused_again_still_counts_as_unresolved(full_store):
    refused = _refusal(full_store)
    messages = _turn(_call(1, action="add", content=LESSON), _result(1, refused),
                     _call(2, action="add", content=LESSON), _result(2, _refusal(full_store)))
    assert _stop(_agent(), messages)[1].continue_turn


def test_non_review_turns_are_untouched(full_store):
    messages = _turn(_call(1, action="add", content=LESSON), _result(1, _refusal(full_store)))
    for origin in ("assistant_tool", "side_question", None):
        assert not _stop(_agent(origin=origin), list(messages))[1].continue_turn


def test_retry_cap_terminal_result_is_not_nudged(full_store):
    rows = []
    for n in range(1, 5):
        out = memory_tool(action="add", target="memory", content=LESSON, store=full_store)
        rows += [_call(n, action="add", content=LESSON), _result(n, out)]
    assert json.loads(rows[-1]["content"]).get("done") is True, rows[-1]
    assert not _stop(_agent(), _turn(*rows))[1].continue_turn


def test_no_match_failure_is_not_an_over_limit_refusal(full_store):
    out = memory_tool(action="remove", target="memory", old_text="nothing like this", store=full_store)
    d = json.loads(out)
    assert d["success"] is False and "usage" not in d, d
    messages = _turn(_call(1, action="remove", old_text="nothing like this"), _result(1, out))
    assert not _stop(_agent(), messages)[1].continue_turn


def test_a_refusal_in_the_reviewed_history_is_not_this_turns(full_store):
    history = [{"role": "user", "content": "save this"}, _call(1, action="add", content=LESSON),
               _result(1, _refusal(full_store)), {"role": "assistant", "content": "ok"}]
    assert not _stop(_agent(), _turn(history=history))[1].continue_turn


def test_the_nudge_rows_are_never_persisted():
    assert "_memory_refusal_synthetic" in _EPHEMERAL_SCAFFOLDING_FLAGS
