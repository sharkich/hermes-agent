"""Regression tests for topic/channel skill auto-injection after /new or /reset.

Covers the fix for issue #6508.

Before the fix:
    1. User sends ``/new`` — ``reset_session`` creates a fresh SessionEntry
       with ``created_at == updated_at``.
    2. User sends the next message.
    3. ``get_or_create_session`` finds the entry and bumps
       ``entry.updated_at = now`` (microseconds after ``created_at``).
    4. ``_handle_message_with_agent`` checks
       ``_is_new_session = (created_at == updated_at) or was_auto_reset``.
       Both are False → ``_is_new_session = False`` → topic/channel skills
       are silently skipped for the first message of a manually reset session.

After the fix:
    ``reset_session`` stamps the new entry with ``is_fresh_reset=True``.
    ``_handle_message_with_agent`` ORs this into ``_is_new_session`` and
    consumes the flag immediately after the check, so subsequent messages
    are treated as continuing the session and the flag does not leak.

We use ``was_auto_reset`` for surprise resets (idle/daily/suspended) and
``is_fresh_reset`` for user-initiated resets because the former also drives
a "Session automatically reset due to inactivity" user-facing notice and
a context-note prepend into the agent's prompt — both wrong for an explicit
/new or /reset.
"""

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore


def _make_store(tmp_path):
    return SessionStore(sessions_dir=tmp_path, config=GatewayConfig())


def _make_source(chat_id="123", user_id="u1"):
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id=chat_id,
        user_id=user_id,
    )


def _is_new_session(entry) -> bool:
    """Mirror of the predicate in ``_handle_message_with_agent``.

    Kept in-sync with the production check so this test fails loudly if the
    upstream logic regresses.
    """
    return (
        entry.created_at == entry.updated_at
        or getattr(entry, "was_auto_reset", False)
        or getattr(entry, "is_fresh_reset", False)
    )


# ---------------------------------------------------------------------------
# reset_session stamps is_fresh_reset=True
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Core regression: _is_new_session stays True after updated_at bump
# ---------------------------------------------------------------------------

class TestIsNewSessionSurvivesUpdatedAtBump:
    def test_is_new_session_true_after_reset_then_next_message(self, tmp_path):
        """The actual bug: _is_new_session was False on message after /reset."""
        store = _make_store(tmp_path)
        source = _make_source()
        store.get_or_create_session(source)
        session_key = store._generate_session_key(source)

        # User sends /reset
        store.reset_session(session_key)

        # Next inbound message — get_or_create_session bumps updated_at
        entry = store.get_or_create_session(source)

        # Before the fix: created_at != updated_at, was_auto_reset=False → False
        # After the fix: is_fresh_reset=True carries the signal through the bump
        assert _is_new_session(entry) is True


# ---------------------------------------------------------------------------
# Vanilla-session behavior is unchanged
# ---------------------------------------------------------------------------

class TestVanillaBehaviorUnaffected:
    def test_ongoing_session_not_flagged_as_new(self, tmp_path):
        store = _make_store(tmp_path)
        source = _make_source()
        first = store.get_or_create_session(source)
        first.is_fresh_reset = False  # the first turn consumed it (_hmwa_open_session)

        # Second message on the same session — updated_at bumps, nothing re-arms the flag
        entry = store.get_or_create_session(source)
        assert entry.is_fresh_reset is False
        assert _is_new_session(entry) is False


# ---------------------------------------------------------------------------
# A new route stays new through native admission (hermes-3f1)
# ---------------------------------------------------------------------------

def _open_session_runner():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._clear_conversation_scope = lambda *args, **kwargs: None
    runner._evict_cached_agent = lambda *args, **kwargs: None
    return runner


class TestNewRouteSurvivesAdmission:
    """Native admission (``SessionAuthority._reserve_route``) resolves the route before the
    turn resolves it again with ``touch_activity=True``; the second touch moved ``updated_at``
    off ``created_at`` and the first turn of every new conversation lost its bound skills."""

    def test_new_route_is_stamped(self, tmp_path):
        entry = _make_store(tmp_path).get_or_create_session(_make_source())
        assert entry.is_fresh_reset is True

    @pytest.mark.asyncio
    async def test_first_turn_after_admission_starts_the_session(self, tmp_path):
        store = _make_store(tmp_path)
        source = _make_source()
        store.get_or_create_session(source)          # admission reserves the route
        entry = store.get_or_create_session(source)  # the turn resolves it again
        assert entry.created_at != entry.updated_at
        runner = _open_session_runner()

        assert await runner._hmwa_open_session(entry, entry.session_key, source) == (False, True)
        runner.hooks.emit.assert_awaited_once()
        assert entry.is_fresh_reset is False

        # The next message continues the session: no second injection, no second session:start
        entry = store.get_or_create_session(source)
        assert await runner._hmwa_open_session(entry, entry.session_key, source) == (False, False)
        runner.hooks.emit.assert_awaited_once()

    def test_stamp_survives_restart_between_admission_and_turn(self, tmp_path):
        store = _make_store(tmp_path)
        source = _make_source()
        store.get_or_create_session(source)
        reloaded = _make_store(tmp_path).get_or_create_session(source)
        assert reloaded.is_fresh_reset is True


# ---------------------------------------------------------------------------
# Persistence through sessions.json round-trip
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_is_fresh_reset_survives_to_dict_from_dict(self, tmp_path):
        """Protect against the gateway restarting between /reset and the
        next message — the flag must be persisted in sessions.json.
        """
        store = _make_store(tmp_path)
        source = _make_source()
        store.get_or_create_session(source)
        session_key = store._generate_session_key(source)
        new_entry = store.reset_session(session_key)

        assert new_entry.is_fresh_reset is True
        restored = SessionEntry.from_dict(new_entry.to_dict())
        assert restored.is_fresh_reset is True

