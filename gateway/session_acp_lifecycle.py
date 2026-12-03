"""ACP v0.9 has no per-session destroy: the last viewer leaving an idle ACP session ends it (#118216).

The in-process adapter stamped ``ended_at`` at its stdio shutdown; under the gateway the ACP process
is only a viewer, so the owner stamps it when the last subscription goes or the gateway stops. Without
a writer, source='acp' rows stay open forever and the ended-session guard keeps prune/archive away.
A later ``session/load`` + prompt reopens the row (``session_local_recovery.reopen_local_session``).
"""
import json
import logging

from hermes_state_local import POLICY_PREFIX, end_idle_local_session, local_lineage_owner, local_receipt
from hermes_state_runtime import RuntimeStoreError

ACP_END_REASON = 'acp_disconnect'


def end_idle_acp_session(authority, session_id):
    """End *session_id* iff it is an ACP-created local session with no viewer and an idle FIFO."""
    live = authority.sessions.get(session_id)
    if live is not None and live.subscribers:
        return False
    try:
        receipt = local_receipt(authority.db, session_id)
    except RuntimeStoreError:
        return False  # not a local session: no ACP policy to end
    if receipt.get('policy', {}).get('source') != 'acp':
        return False
    try:
        return bool(end_idle_local_session(authority.db, epoch=authority.epoch, session_id=session_id,
                                           target_id=receipt['entry']['session_id'], reason=ACP_END_REASON))
    except (RuntimeStoreError, KeyError, TypeError):
        logging.getLogger(__name__).warning('ACP session %s not ended', session_id, exc_info=True)
        return False


def end_idle_viewer_session(authority, session_id, reason):
    """``session.detach {end_reason}`` from the last viewer: end *session_id*'s idle local row with the
    viewer's own reason (main's classic CLI ``end_session(sid, 'cli_close')`` and its switch reasons).
    ACP rows keep their own reason; a busy FIFO keeps the row open, as for ACP."""
    live = authority.sessions.get(session_id)
    if live is not None and live.subscribers:
        return False
    try:
        receipt = local_receipt(authority.db, session_id)
    except RuntimeStoreError:
        return False  # not a local session: nothing this verb may end
    if receipt.get('policy', {}).get('source') == 'acp':
        return end_idle_acp_session(authority, session_id)
    try:
        return bool(end_idle_local_session(authority.db, epoch=authority.epoch, session_id=session_id,
                                           target_id=receipt['entry']['session_id'], reason=reason))
    except (RuntimeStoreError, KeyError, TypeError):
        logging.getLogger(__name__).warning('local session %s not ended', session_id, exc_info=True)
        return False


async def reopen_if_reattached(authority, session_id, ended):
    """On the owner loop after the close committed: a viewer attached meanwhile, so the session
    it watches is live again (the stamp would make active work prune/archive eligible)."""
    live = authority.sessions.get(session_id)
    if ended and live is not None and live.subscribers:
        import asyncio
        target = local_receipt(authority.db, session_id)['entry']['session_id']
        await asyncio.to_thread(authority.db.reopen_session, target)
    return ended


# Open rows of the ACP surface: the creation label, or a row the gateway relabelled 'local' on a
# peer refresh (created_source keeps 'acp'). Both branches search idx_sessions_source_id by source
# (the planner has no statistics, so the local branch walks source='local' rows and checks
# created_source); either way it is bounded by session rows, never by state_meta receipts.
_ACP_CANDIDATES_SQL = (
    "SELECT id FROM sessions WHERE ended_at IS NULL AND source='acp' "
    "UNION SELECT id FROM sessions WHERE ended_at IS NULL AND source='local' AND created_source='acp'")


def _acp_owner(conn, session_id):
    """The creation id whose receipt governs physical segment *session_id*: the lineage owner, else
    (a legacy-bound target, whose receipt may lack a lineage) its ``chat_id`` when that receipt's
    entry is this very row, else *session_id* itself."""
    owner = local_lineage_owner(conn, session_id)
    if owner != session_id:
        return owner
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    chat_id = row[0] if row else None
    if not chat_id or chat_id == session_id:
        return session_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + chat_id,)).fetchone()
    try:
        bound = json.loads(saved[0])['entry']['session_id'] if saved else None
    except (TypeError, ValueError, KeyError):
        return session_id
    return chat_id if bound == session_id else session_id


def end_idle_acp_sessions(authority):
    """Gateway shutdown: every ACP session nobody is viewing, attached this run or not.

    Work is O(open ACP-surface rows), not O(receipts): candidates come from the sessions indexes,
    each is mapped to its owner, and the unchanged per-owner check (receipt ``policy.source`` stays
    the final filter) decides."""
    with authority.db._read_ctx() as conn:
        candidates = [row[0] for row in conn.execute(_ACP_CANDIDATES_SQL)]
        owners = list(dict.fromkeys(_acp_owner(conn, sid) for sid in candidates))
    return sum(end_idle_acp_session(authority, owner) for owner in owners)
