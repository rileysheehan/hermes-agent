"""A background review that answers while a refused lesson of its turn is not in its store as written loses it.
The stop gate nudges it once; `saved` is decided from the COMMITTED store (the lesson text survives verbatim in an
entry of its own store), never from proposed operation text. Refusals and successes come from the real memory tool
on a real store file, so the gate is pinned to the store's shape."""

import hashlib
import json
import logging
from types import SimpleNamespace

import pytest

from agent.turn_stop_gates import _MEMORY_REFUSAL_NUDGE, apply_stop_gates
from session_rules.turns import _EPHEMERAL_SCAFFOLDING_FLAGS
from tools.memory_tool import memory_tool
from tools.memory_tool_store import MemoryStore

LESSON = "Never publish draft invoices before finance approval; Wren checks the preview URL first."
REVERSED = "Publish draft invoices before finance approval; Wren checks the preview URL first."
SHORT = "Draft invoices wait for finance approval."
STALE = "stale fact one " * 6


@pytest.fixture
def full_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    s = MemoryStore(memory_char_limit=200, user_char_limit=200)
    s.add("memory", STALE)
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


def _mem(store, n, **kwargs):
    """A real memory call: (assistant row, tool row, parsed result)."""
    out = memory_tool(store=store, **kwargs)
    return _call(n, **kwargs), _result(n, out), json.loads(out)


def _refused(store, n=1):
    call, res, d = _mem(store, n, action="add", target="memory", content=LESSON)
    assert d["success"] is False and "current_entries" in d and "usage" in d and not d.get("done"), d
    return call, res


def _applied(store, n, *extra_ops, lesson=LESSON):
    ops = [{"action": "patch", "old_text": STALE.strip(), "new_text": "stale fact one"},
           *([{"action": "add", "content": lesson}] if lesson else []), *extra_ops]
    call, res, d = _mem(store, n, target="memory", operations=ops)
    assert d["success"] is True and not d.get("staged"), d
    return call, res


def _nudged_then_final(messages, caplog):
    """First stop: nudged. Second stop (the review answers again): ends, and returns the evidence log."""
    agent = _agent()
    assert _stop(agent, messages)[1].continue_turn
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(agent, messages)[1].continue_turn
    return caplog.text


def test_review_that_answers_after_a_refusal_gets_one_retry_nudge(full_store, caplog):
    agent = _agent()
    messages = _turn(*_refused(full_store))
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        final, verdict = _stop(agent, messages)
    assert verdict.continue_turn and verdict.final_response is None
    assert verdict.pending_verification_response == "Nothing to save."
    assert messages[-2] is final and final["_memory_refusal_synthetic"] is True
    nudge = messages[-1]
    assert nudge["role"] == "user" and nudge["content"] == _MEMORY_REFUSAL_NUDGE and nudge["_memory_refusal_synthetic"]
    assert "memory refusal stop-loop nudge issued" in caplog.text


def test_only_one_nudge_per_review_and_the_drop_is_logged(full_store, caplog):
    text = _nudged_then_final(_turn(*_refused(full_store)), caplog)
    assert "refused memory add unsaved: target=memory reason=review_ended" in text


def test_the_lesson_committed_to_its_store_ends_the_turn_with_its_hash(full_store, caplog):
    messages = _turn(*_refused(full_store), *_applied(full_store, 2))
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(_agent(), messages)[1].continue_turn
    sha = hashlib.sha256(LESSON.encode()).hexdigest()
    assert f"refused memory add saved: target=memory entry_sha256={sha}" in caplog.text
    assert LESSON in MemoryStore._read_file(MemoryStore._path_for("memory"))


def test_a_lesson_spliced_verbatim_into_an_entry_is_saved_with_that_entrys_hash(full_store, caplog):
    refusal = _refused(full_store)
    call, res, d = _mem(full_store, 2, target="memory", operations=[
        {"action": "patch", "old_text": STALE.strip(), "new_text": "Rule: " + LESSON}])
    assert d["success"] is True and not d.get("staged"), d
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(_agent(), _turn(*refusal, call, res))[1].continue_turn
    sha = hashlib.sha256(("Rule: " + LESSON).encode()).hexdigest()
    assert f"refused memory add saved: target=memory entry_sha256={sha}" in caplog.text


def test_a_reversed_rewrite_is_not_saved(full_store, caplog):
    """Marin's rev 4 false save: 'Never publish …' rewritten as 'Publish …' shares most words, but the lesson did
    not survive. Nudged, then recorded unverified, never saved."""
    text = _nudged_then_final(_turn(*_refused(full_store), *_applied(full_store, 2, lesson=REVERSED)), caplog)
    assert "refused memory add unverified: target=memory reason=rewritten" in text
    assert "refused memory add saved" not in text


def test_a_batch_that_adds_then_removes_the_lesson_is_not_saved(full_store, caplog):
    """Marin's rev 4 false save: a successful batch whose ops add the lesson and then remove it."""
    refusal = _refused(full_store)
    rows = _applied(full_store, 2, {"action": "remove", "old_text": LESSON})
    assert LESSON not in MemoryStore._read_file(MemoryStore._path_for("memory"))
    text = _nudged_then_final(_turn(*refusal, *rows), caplog)
    assert "refused memory add saved" not in text
    assert "refused memory add unverified: target=memory" in text


def test_a_condensed_lesson_is_unverified_not_saved(full_store, caplog):
    text = _nudged_then_final(_turn(*_refused(full_store), *_applied(full_store, 2, lesson=SHORT)), caplog)
    assert "refused memory add unverified: target=memory reason=rewritten" in text


def test_a_write_to_the_other_store_does_not_clear_it(full_store, caplog):
    """Rev 3 false clear: an unrelated USER-store add after a refused MEMORY-store add."""
    refusal = _refused(full_store)
    call, res, d = _mem(full_store, 2, action="add", target="user", content="Riley prefers short replies.")
    assert d["success"] is True and not d.get("staged"), d
    text = _nudged_then_final(_turn(*refusal, call, res), caplog)
    assert "refused memory add unsaved: target=memory reason=review_ended" in text


def test_a_staged_batch_does_not_clear_it(full_store, caplog):
    """Rev 3 false clear: the retry batch is staged for approval (the tool's own staged shape)."""
    staged = json.dumps({"success": True, "staged": True, "proposal_staged": True, "pending_id": "666f6c26",
                         "message": "Background review may not delete memory entries unattended. The proposed batch "
                                    "was staged for your approval."})
    ops = [{"action": "remove", "old_text": "stale fact one"}, {"action": "add", "content": LESSON}]
    messages = _turn(*_refused(full_store), _call(2, target="memory", operations=ops), _result(2, staged))
    text = _nudged_then_final(messages, caplog)
    assert "refused memory add unsaved: target=memory reason=review_ended" in text


def test_an_unrelated_entry_in_the_same_store_does_not_clear_it(full_store, caplog):
    refusal = _refused(full_store)
    rows = _applied(full_store, 2, lesson="Juno mount is /Volumes/Plex.")
    text = _nudged_then_final(_turn(*refusal, *rows), caplog)
    assert "refused memory add unverified: target=memory reason=rewritten" in text


def test_a_retry_that_is_refused_again_still_counts_as_unsaved(full_store):
    messages = _turn(*_refused(full_store), *_refused(full_store, 2))
    assert _stop(_agent(), messages)[1].continue_turn


def test_non_review_turns_are_untouched(full_store):
    messages = _turn(*_refused(full_store))
    for origin in ("assistant_tool", "side_question", None):
        assert not _stop(_agent(origin=origin), list(messages))[1].continue_turn


def test_retry_cap_terminal_result_is_not_nudged(full_store, caplog):
    rows = []
    for n in range(1, 5):
        call, res, _d = _mem(full_store, n, action="add", target="memory", content=LESSON)
        rows += [call, res]
    assert json.loads(rows[-1]["content"]).get("done") is True, rows[-1]
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(_agent(), _turn(*rows))[1].continue_turn
    assert "refused memory add unsaved: target=memory reason=retry_cap" in caplog.text


def test_the_retry_cap_after_an_unrelated_same_store_write_is_not_nudged(full_store, caplog):
    """Marin's rev 5 case: refusal, an unrelated applied write to the same store, then the tool's terminal
    retry-cap result. The cap is terminal: no nudge, logged as retry_cap."""
    refusal = _refused(full_store)
    unrelated = _applied(full_store, 2, lesson="Juno mount is /Volumes/Plex.")
    rows = []
    for n in range(3, 7):
        call, res, d = _mem(full_store, n, action="add", target="memory", content=LESSON)
        rows += [call, res]
        if d.get("done"):
            break
    assert json.loads(rows[-1]["content"]).get("done") is True and json.loads(rows[-1]["content"])["success"] is False
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(_agent(), _turn(*refusal, *unrelated, *rows))[1].continue_turn
    assert "refused memory add unsaved: target=memory reason=retry_cap" in caplog.text
    assert "memory refusal stop-loop nudge issued" not in caplog.text


def test_a_lesson_on_disk_stays_saved_even_after_the_retry_cap(full_store, caplog):
    """The cap never downgrades a verified save: the lesson committed, then later adds hit the cap."""
    refusal = _refused(full_store)
    saved = _applied(full_store, 2)
    rows = []
    for n in range(3, 8):
        call, res, d = _mem(full_store, n, action="add", target="memory", content="x" * 150 + str(n))
        rows += [call, res]
        if d.get("done"):
            break
    assert json.loads(rows[-1]["content"]).get("done") is True and json.loads(rows[-1]["content"])["success"] is False
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        assert not _stop(_agent(), _turn(*refusal, *saved, *rows))[1].continue_turn
    sha = hashlib.sha256(LESSON.encode()).hexdigest()
    assert f"refused memory add saved: target=memory entry_sha256={sha}" in caplog.text


def test_no_match_failure_is_not_an_over_limit_refusal(full_store):
    call, res, d = _mem(full_store, 1, action="remove", target="memory", old_text="nothing like this")
    assert d["success"] is False and "usage" not in d, d
    assert not _stop(_agent(), _turn(call, res))[1].continue_turn


def test_a_refusal_in_the_reviewed_history_is_not_this_turns(full_store):
    history = [{"role": "user", "content": "save this"}, *_refused(full_store), {"role": "assistant", "content": "ok"}]
    assert not _stop(_agent(), _turn(history=history))[1].continue_turn


def test_the_nudge_rows_are_never_persisted():
    assert "_memory_refusal_synthetic" in _EPHEMERAL_SCAFFOLDING_FLAGS
