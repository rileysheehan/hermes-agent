"""End to end through the real turn loop: a review fork whose memory add is refused, and which then
answers "Nothing to save.", is nudged once, retries as one batch and the lesson lands in the store; a retry
staged for approval is recorded as unsaved."""

import hashlib
import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from run_agent import AIAgent
from tools.memory_tool import MEMORY_SCHEMA
from tools.memory_tool_store import MemoryStore

LESSON = "Wren: a site preview needs the branch deploy URL, not the main one; check it before posting."


def _text(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           model="test/model", usage=None)


def _memory_call(call_id, **args):
    tc = SimpleNamespace(id=call_id, type="function",
                         function=SimpleNamespace(name="memory", arguments=json.dumps(args)))
    message = SimpleNamespace(content="", tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                           model="test/model", usage=None)


@pytest.fixture
def review_fork(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[{"type": "function", "function": MEMORY_SCHEMA}]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(session_id="review-refusal", api_key="k", base_url="https://example.invalid/v1",
                        provider="openai-compat", model="test/model", max_iterations=8, quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent._cached_system_prompt = "stable test prompt"
    agent._session_db = None
    agent.save_trajectories = False
    agent.compression_enabled = False
    agent._cleanup_task_resources = lambda *_a, **_kw: None
    agent._save_trajectory = lambda *_a, **_kw: None
    store = MemoryStore(memory_char_limit=200, user_char_limit=200)
    store.add("memory", "stale fact one " * 6)
    store.add("memory", "stale fact two " * 5)
    agent._memory_store, agent._memory_manager = store, None
    agent.valid_tool_names = set(getattr(agent, "valid_tool_names", set()) or set()) | {"memory"}
    return agent, store


def _script(agent, replies):
    seen = []

    def model_call(api_kwargs):
        seen.append(api_kwargs)
        return replies[len(seen) - 1]

    agent._interruptible_api_call = model_call
    return seen


def test_refused_review_is_nudged_and_the_retry_lands(review_fork, caplog, monkeypatch):
    agent, store = review_fork
    agent._memory_write_origin = "background_review"
    # Mercury's homes run `apply` (the review consolidates directly); the default `stage` is the next test.
    monkeypatch.setattr("tools.memory_tool.unattended_consolidation_mode", lambda: "apply")
    ops = [{"action": "patch", "old_text": "stale fact one " * 5 + "stale fact one", "new_text": "stale fact one"},
           {"action": "add", "content": LESSON}]
    seen = _script(agent, [_memory_call("c1", action="add", target="memory", content=LESSON),
                           _text("Nothing to save."),
                           _memory_call("c2", target="memory", operations=ops),
                           _text("Saved the lesson.")])
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        result = agent.run_conversation("Review the conversation above and consider saving to memory.")
    assert len(seen) == 4, [m.get("content") for m in result["messages"]]
    tools = [json.loads(m["content"]) for m in result["messages"] if m.get("role") == "tool"]
    assert tools[0]["success"] is False and "current_entries" in tools[0]
    assert tools[1]["success"] is True and not tools[1].get("staged"), tools[1]
    assert LESSON in store.memory_entries
    sha = hashlib.sha256(LESSON.encode()).hexdigest()
    assert f"refused memory add saved: target=memory action=add entry_sha256={sha}" in caplog.text
    nudged = [m for m in result["messages"] if m.get("_memory_refusal_synthetic")]
    assert [m["role"] for m in nudged] == ["assistant", "user"]   # flagged: persistence skips both
    assert result["final_response"] == "Saved the lesson."


def test_a_retry_staged_for_approval_is_logged_unsaved(review_fork, caplog):
    """Default unattended policy (`stage`): a batch that removes an entry is staged, not applied. The gate
    nudges once, and the review's end records the lesson as unsaved; the approval path is left as it is."""
    agent, store = review_fork
    agent._memory_write_origin = "background_review"
    ops = [{"action": "remove", "old_text": "stale fact one"}, {"action": "add", "content": LESSON}]
    seen = _script(agent, [_memory_call("c1", action="add", target="memory", content=LESSON),
                           _text("Nothing to save."),
                           _memory_call("c2", target="memory", operations=ops),
                           _text("Staged it.")])
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        result = agent.run_conversation("Review the conversation above and consider saving to memory.")
    assert len(seen) == 4
    tools = [json.loads(m["content"]) for m in result["messages"] if m.get("role") == "tool"]
    assert tools[1].get("staged") is True, tools[1]
    assert LESSON not in store.memory_entries
    assert "refused memory add unsaved: target=memory reason=review_ended" in caplog.text
    assert "refused memory add saved" not in caplog.text


def test_a_normal_turn_with_the_same_refusal_ends_as_before(review_fork):
    agent, store = review_fork
    agent._memory_write_origin = "assistant_tool"
    seen = _script(agent, [_memory_call("c1", action="add", target="memory", content=LESSON),
                           _text("Nothing to save.")])
    result = agent.run_conversation("remember this")
    assert len(seen) == 2 and result["final_response"] == "Nothing to save."
    assert LESSON not in store.memory_entries
