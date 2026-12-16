"""Text-response stop gates for the conversation turn loop.

When the model stops with a text answer, five gates may instead append the answer as an
interim row plus a user-role nudge and continue the turn: late language-server verdicts on this
turn's edits (a durable row, see ``_late_lsp_verdicts``), verify-on-stop (#65919),
the ``pre_verify`` plugin hook after code edits, the kanban worker terminal-tool guard, and a
background review that answered after a refused memory add (one retry nudge).
Each keeps the candidate answer as a budget-exhaustion fallback
(``pending_verification_response``) and clears ``final_response`` so the finalizer can tell
this gate from error exits (#61631). Nothing here imports ``agent.conversation_loop`` at
module level (cycle).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.message_metadata import append_message

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class StopGateVerdict:
    """``continue_turn`` True → a nudge was appended; re-enter the turn loop with
    ``final_response=None`` and the pending-verification fields updated."""

    continue_turn: bool
    final_response: Any
    pending_verification_response: Any
    pending_verification_response_previewed: Any


def _verify_on_stop_nudge(agent) -> Optional[str]:
    try:
        from agent.verification_stop import (
            build_verify_on_stop_nudge, verify_on_stop_enabled
        )

        if verify_on_stop_enabled():
            return build_verify_on_stop_nudge(
                session_id=getattr(agent, "session_id", None),
                changed_paths=getattr(agent, "_turn_file_mutation_paths", set()),
                attempts=getattr(agent, "_verification_stop_nudges", 0),
            )
    except Exception:
        logger.debug("verification stop-loop check failed", exc_info=True)
    return None


def _pre_verify_nudge(agent, final_response, attempt: int) -> Optional[str]:
    """After code edits a registered ``pre_verify`` hook may keep the agent going one
    more turn; no default continuation cost."""
    _edited = sorted(getattr(agent, "_turn_file_mutation_paths", set()) or [])
    try:
        from agent.verify_hooks import max_verify_nudges
        from hermes_cli.lifecycle import has_hook
        from hermes_cli.plugins import get_pre_verify_continue_message

        if _edited and has_hook("pre_verify") and attempt < max_verify_nudges():
            # Posture is fixed for the session — resolve once + cache.
            coding = getattr(agent, "_resolved_is_coding", None)
            if coding is None:
                from agent.coding_context import is_coding_context
                coding = bool(is_coding_context(platform=getattr(agent, "platform", "") or ""))
                agent._resolved_is_coding = coding
            return get_pre_verify_continue_message(
                session_id=getattr(agent, "session_id", None) or "",
                platform=getattr(agent, "platform", "") or "",
                model=getattr(agent, "model", "") or "", coding=coding, attempt=attempt,
                final_response=final_response, changed_paths=_edited,
            )
    except Exception:
        logger.debug("pre_verify hook check failed", exc_info=True)
    return None


def _kanban_stop_nudge(agent, messages) -> Optional[str]:
    """Workers must end with a terminal board tool (kanban_complete / kanban_block /
    kanban_request_review / kanban_request_changes); a narrated stop is recorded
    as protocol_violation, so nudge once or twice first."""
    try:
        from agent.kanban_stop import build_kanban_stop_nudge

        return build_kanban_stop_nudge(
            messages=messages, attempts=getattr(agent, "_kanban_stop_nudges", 0)
        )
    except Exception:
        logger.debug("kanban stop-loop check failed", exc_info=True)
        return None


_MAX_LSP_TURN_END_NOTES = 3

_MEMORY_REFUSAL_NUDGE = (
    "The memory tool refused your add above as over the store's limit, and that lesson is not in the store as "
    "written. Retry it once now: ONE memory call whose 'operations' list shortens (patch) or removes the stalest "
    "entries in current_entries AND adds the lesson. The limit is checked only on the batch result. If you already "
    "saved a shortened form of it on purpose, say so in one line instead."
)


def _memory_lessons(args: dict) -> list[str]:
    """The text a refused memory call tried to store: its adds; failing those its replace/patch text."""
    ops = args.get("operations")
    ops = [op for op in ops if isinstance(op, dict)] if isinstance(ops, list) else [args]
    texts = {a: [] for a in ("add", "replace", "patch")}
    for op in ops:
        text = op.get("content") or op.get("new_text")
        if op.get("action") in texts and isinstance(text, str) and text.strip():
            texts[op["action"]].append(text.strip())
    return texts["add"] or texts["replace"] or texts["patch"]


def _memory_refusals(messages) -> list[dict]:
    """This review turn's over-limit memory refusals, each bound to ITS call: the store (``target``), the lesson
    text it tried to store, whether the SAME store applied a write afterwards (``success: true``, not ``staged``)
    and whether the per-turn retry cap ended it (``success: false`` + ``done``). A refusal is the store's
    ``_failure_with_entries`` result (``success: false`` + ``current_entries`` + ``usage``). The turn starts after
    its last real user row (a retry nudge is not). Whether the lesson was saved is NOT decided here: proposed
    operation text proves nothing (a batch can add then remove it, a rewrite can reverse it);
    :func:`_memory_refusal_status` reads the committed store."""
    start = next((i for i in range(len(messages) - 1, -1, -1)
                  if isinstance(messages[i], dict) and messages[i].get("role") == "user"
                  and not messages[i].get("_memory_refusal_synthetic")), None)
    if start is None:
        return []
    calls: dict[Any, tuple[Any, dict]] = {}
    refusals: list[dict] = []
    for m in messages[start + 1:]:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, ValueError):
                    args = {}
                calls[tc.get("id")] = (fn.get("name"), args if isinstance(args, dict) else {})
            continue
        if m.get("role") != "tool":
            continue
        name, args = calls.get(m.get("tool_call_id"), (m.get("name"), {}))
        if (m.get("name") or name) != "memory":
            continue
        try:
            d = json.loads(m.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        target = args.get("target") or "memory"
        if d.get("success") is False and d.get("done"):
            for r in refusals:
                r["capped"] = True
        elif d.get("success") is False and "current_entries" in d and "usage" in d:
            refusals.append({"call": m.get("tool_call_id"), "target": target, "lessons": _memory_lessons(args),
                             "applied": False, "capped": False})
        elif d.get("success") is True and not d.get("staged") and not d.get("proposal_staged"):
            for r in refusals:
                if r["target"] == target:
                    r["applied"] = True
    return refusals


def _committed_entries(target: str) -> Optional[list[str]]:
    """The store's entries as committed on disk now, or None when they cannot be read."""
    try:
        from tools.memory_tool_store import MemoryStore

        path = MemoryStore._path_for(target)
        return MemoryStore._read_file(path) if path.exists() else []
    except Exception:
        logger.debug("memory refusal gate could not read the %s store", target, exc_info=True)
        return None


def _memory_refusal_status(r: dict) -> tuple[str, str]:
    """(status, detail) of one refusal against the committed store.

    ``saved``: every lesson text survives verbatim inside an entry of its own store now (detail: that entry's
    sha256, or the last one's when there are several). ``retry_cap``: not found and the store's per-turn retry cap
    ended it; the cap is terminal, so it wins over an earlier applied write and is never nudged past.
    ``unverified``: not found, but the same store applied a write after the refusal (a rewrite or condensation that
    cannot be checked). ``review_ended``: nothing applied to that store."""
    entries = _committed_entries(r["target"]) if r["lessons"] else None
    if entries is not None:
        hits = [next((e for e in entries if lesson in e), None) for lesson in r["lessons"]]
        if all(hits):
            return "saved", hashlib.sha256(hits[-1].strip().encode()).hexdigest()
    if r["capped"]:
        return "retry_cap", ""
    if r["applied"]:
        return "unverified", "store_unreadable" if r["lessons"] and entries is None else "rewritten"
    return "review_ended", ""


def _memory_refusal_nudge(agent, messages) -> Optional[str]:
    """A background review that answers while a refused lesson of this turn is not in its store as written:
    nudge it once to retry (never past the store's retry cap). When the review ends, log one evidence line per
    refusal, judged from the committed store: ``refused memory add saved: target=… entry_sha256=…``,
    ``refused memory add unverified: target=… reason=…`` or ``refused memory add unsaved: target=…
    reason=retry_cap|review_ended``. Review forks only."""
    if getattr(agent, "_memory_write_origin", None) != "background_review":
        return None
    refusals = _memory_refusals(messages)
    if not refusals:
        return None
    statuses = [(r, *_memory_refusal_status(r)) for r in refusals]
    if not getattr(agent, "_memory_refusal_nudges", 0) and any(s in ("unverified", "review_ended")
                                                                 for _r, s, _d in statuses):
        return _MEMORY_REFUSAL_NUDGE
    logged = getattr(agent, "_memory_refusal_logged", None)
    if not isinstance(logged, set):
        logged = agent._memory_refusal_logged = set()
    for r, status, detail in statuses:
        if r["call"] in logged:
            continue
        logged.add(r["call"])
        if status == "saved":
            logger.info("refused memory add saved: target=%s entry_sha256=%s", r["target"], detail)
        elif status == "unverified":
            logger.info("refused memory add unverified: target=%s reason=%s", r["target"], detail)
        else:
            logger.info("refused memory add unsaved: target=%s reason=%s", r["target"], status)
    return None


def _late_lsp_verdicts(agent) -> Optional[str]:
    """Language-server verdicts on this turn's edits that no tool result carried yet (the edit was the
    last tool call; a one-shot run has no next turn to carry them): waits briefly for checks still
    running (``agent.lsp.deferred.settle_for_agent``) and returns them as a message for the model."""
    issued = getattr(agent, "_lsp_turn_end_notes", 0)
    if not isinstance(issued, int) or issued >= _MAX_LSP_TURN_END_NOTES:
        return None
    try:
        from agent.lsp.deferred import settle_for_agent

        notes = settle_for_agent(agent)
    except Exception:
        logger.debug("late LSP verdict check failed", exc_info=True)
        return None
    if not notes:
        return None
    body = "\n\n".join(text for _path, text in notes)
    return ("[System note: the language server reported problems in files you edited this turn, after "
            "those tool results had returned. Fix them if they are real, then give your final answer.]\n\n"
            + body)


def _append_interim_answer(agent, final_msg, messages, conversation_history, flush_fail_msg: str) -> None:
    """Real content: persist and emit as interim so the user sees the attempted answer;
    only the nudge is flagged synthetic (#65919). A held turn's answer (typed hidden) is not shown
    and flushes with the turn instead, so a budget fallback can still publish it as the rewrite."""
    agent._emit_interim_assistant_message(final_msg)
    append_message(messages, final_msg)
    if final_msg.get("display_kind") == "hidden":
        return
    try:
        agent._flush_messages_to_session_db(messages, conversation_history)
    except Exception:
        logger.debug(flush_fail_msg, exc_info=True)


def apply_stop_gates(
    agent: Any, final_msg: dict[str, Any], *, final_response: Any, messages: list[dict[str, Any]],
    conversation_history: Any, pending_verification_response: Any,
    pending_verification_response_previewed: Any,
) -> StopGateVerdict:
    """Run verify-on-stop → pre_verify hook → kanban stop guard, in that order. Nudges
    are user-role rows appended only after the assistant answer row, so role alternation
    holds. Hook lookups are imported lazily from their origin modules (tests patch them
    there)."""

    def _continue(nudge: str, flag: str) -> StopGateVerdict:
        """Append the synthetic nudge row and hand the turn back to the loop."""
        append_message(messages, {"role": "user", "content": nudge, flag: True})
        agent._session_messages = messages
        # Keep the answer only as a budget-exhaustion fallback; clear ``final_response`` so
        # the finalizer can tell this gate from error exits. Mark previewed only if the
        # candidate is reused (#61631).
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            # Prefix semantics on purpose: the streamed prefix IS on screen here. The gateway
            # interim verdict uses _interim_content_fully_streamed instead (#88954).
            pending_verification_response_previewed=agent._interim_content_was_streamed(
                final_response or ""
            ),
        )

    _lsp_note = _late_lsp_verdicts(agent)
    if _lsp_note:
        agent._lsp_turn_end_notes = getattr(agent, "_lsp_turn_end_notes", 0) + 1  # int: checked above
        final_msg["finish_reason"] = "verification_required"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "late-LSP interim flush failed"
        )
        # A durable row (no scaffolding flag): it is never stripped, so no sent byte changes later.
        append_message(messages, {"role": "user", "content": _lsp_note})
        agent._session_messages = messages
        logger.debug("late LSP verdicts delivered before the final answer (%d)", agent._lsp_turn_end_notes)
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            pending_verification_response_previewed=agent._interim_content_was_streamed(final_response or ""),
        )

    _verify_nudge = _verify_on_stop_nudge(agent)
    if _verify_nudge:
        agent._verification_stop_nudges = getattr(agent, "_verification_stop_nudges", 0) + 1
        final_msg["finish_reason"] = "verification_required"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "verify-on-stop interim flush failed"
        )
        verdict = _continue(_verify_nudge, "_verification_stop_synthetic")
        # Internal nudge: stay silent on the terminal, debug-log only.
        logger.debug("verification stop-loop nudge issued (attempt %d)", agent._verification_stop_nudges)
        return verdict

    _attempt = getattr(agent, "_pre_verify_nudges", 0)
    _verify_nudge2 = _pre_verify_nudge(agent, final_response, _attempt)
    if _verify_nudge2:
        agent._pre_verify_nudges = _attempt + 1
        final_msg["finish_reason"] = "verify_hook_continue"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "pre_verify interim flush failed"
        )
        verdict = _continue(_verify_nudge2, "_pre_verify_synthetic")
        logger.debug("pre_verify nudge issued (attempt %d)", agent._pre_verify_nudges)
        return verdict

    _kanban_nudge = _kanban_stop_nudge(agent, messages)
    if _kanban_nudge:
        agent._kanban_stop_nudges = getattr(agent, "_kanban_stop_nudges", 0) + 1
        final_msg["finish_reason"] = "kanban_terminal_required"
        final_msg["_kanban_stop_synthetic"] = True
        append_message(messages, final_msg)
        verdict = _continue(_kanban_nudge, "_kanban_stop_synthetic")
        logger.info(
            "kanban stop-loop nudge issued (attempt %d) task=%s",
            agent._kanban_stop_nudges,
            os.environ.get("HERMES_KANBAN_TASK", ""),
        )
        agent._emit_diagnostic_status(
            "⚠️ Kanban worker tried to exit without a terminal board call "
            "(kanban_complete/kanban_request_review/kanban_block) — nudging to finish"
        )
        return verdict
    _memory_nudge = _memory_refusal_nudge(agent, messages)
    if _memory_nudge:
        agent._memory_refusal_nudges = 1
        final_msg["finish_reason"] = "memory_retry_required"
        final_msg["_memory_refusal_synthetic"] = True
        append_message(messages, final_msg)
        verdict = _continue(_memory_nudge, "_memory_refusal_synthetic")
        logger.info("memory refusal stop-loop nudge issued: review answered after a refused memory add")
        return verdict
    return StopGateVerdict(
        continue_turn=False, final_response=final_response,
        pending_verification_response=pending_verification_response,
        pending_verification_response_previewed=pending_verification_response_previewed,
    )
