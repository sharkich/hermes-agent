"""ACP v0.9 has no per-session destroy: the last viewer leaving an idle ACP session is its end (#118216).

Real authority + SQLite. Without an ``ended_at`` writer on the gateway path, source='acp' rows stay
open forever and the ended-session guard keeps prune/archive away from them.
"""
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_last_viewer_or_shutdown_ends_only_idle_acp_sessions(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.run_runtime import settle_gateway_runtime
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_state_local import local_receipt

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': [], 'acp': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    db = authority.db

    def viewer():
        return AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})

    owner = viewer().actor

    def create(source, request_id):
        ref = create_local_session(authority, owner, {'request_id': request_id, 'source': source,
                                                      'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
        return ref, local_receipt(db, ref.session_id)['entry']['session_id']

    def ended(target):
        row = db.get_session(target)
        return row['ended_at'] is not None, row['end_reason']

    async def resume(connection, ref):
        reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                           'params': {'session_id': ref.session_id}})
        assert 'result' in reply, reply

    try:
        acp, acp_row = create('acp', 'editor')
        gui, gui_row = create('gui', 'desktop')
        busy, busy_row = create('acp', 'busy-editor')
        _unseen, unseen_row = create('acp', 'unseen-editor')
        first, second = viewer(), viewer()
        for connection in (first, second):
            await resume(connection, acp)
            await resume(connection, gui)
        await resume(first, busy)
        authority._schedule = lambda ref: None
        await authority.submit(first.actor, Submission('queued', busy, {'text': 'later'}, 'queue'))

        await first.close()
        assert ended(acp_row) == (False, None), 'another viewer still holds the ACP session'
        assert ended(busy_row) == (False, None), 'a queued admission keeps the ACP session open'
        await second.close()
        assert ended(acp_row) == (True, 'acp_disconnect')
        assert ended(gui_row) == (False, None), 'only ACP sessions end on disconnect'
        assert ended(busy_row) == (False, None)

        # Gateway shutdown ends the ACP sessions nobody is viewing (never attached this run included).
        await settle_gateway_runtime(runner)
        assert ended(unseen_row) == (True, 'acp_disconnect')
        assert ended(busy_row) == (False, None) and ended(gui_row) == (False, None)
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_acp_session_left_mid_turn_ends_once_its_fifo_drains(tmp_path, monkeypatch):
    """The last viewer leaving during a turn cannot end the session; the drain going idle must."""
    import asyncio
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_state_local import local_receipt

    release, started = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):  # the model turn; drain + settlement stay real
        started.set()
        await release.wait()
        return 'done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'acp': [], 'gui': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    try:
        rows = {}
        for source in ('acp', 'gui'):
            viewer = AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})
            ref = create_local_session(authority, viewer.actor, {'request_id': source, 'source': source,
                                       'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
            target = local_receipt(authority.db, ref.session_id)['entry']['session_id']
            reply = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': ref.session_id}})
            assert 'result' in reply, reply
            started.clear()
            await authority.submit(viewer.actor, Submission(source + '-turn', ref, {'text': 'work'}, 'queue'))
            await asyncio.wait_for(started.wait(), 10)  # the turn is running, not merely queued
            await viewer.close()
            assert authority.db.get_session(target)['ended_at'] is None, 'running work keeps the session open'
            rows[source] = ref, target
        release.set()
        for ref, _ in rows.values():
            await authority.sessions[ref.session_id].task
        acp_row = authority.db.get_session(rows['acp'][1])
        assert (acp_row['ended_at'] is not None, acp_row['end_reason']) == (True, 'acp_disconnect')
        assert authority.db.get_session(rows['gui'][1])['ended_at'] is None, 'only ACP sessions end on idle'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shutdown_sweep_reads_only_open_acp_rows_never_the_receipt_prefix(tmp_path, monkeypatch):
    """Stop cost is O(open ACP-surface rows): 25,000 non-ACP receipts are never listed or read (hermes-tru).

    Candidates come from the sessions indexes; a reset child maps to its owner, a row relabelled
    'local' by a peer refresh (created_source stays 'acp') is still found.
    """
    import json
    import time
    from contextlib import contextmanager
    from gateway import run
    from gateway import session_acp_lifecycle
    from gateway.config import GatewayConfig
    from gateway.run_runtime import settle_gateway_runtime
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_state_local import POLICY_PREFIX, local_receipt
    from hermes_state_local_lineage import reset_local_target

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': [], 'acp': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store._db, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='owner')
    db = authority.db
    try:
        def viewer():
            return AuthorityConnection(authority, object(), {'user_id': 'human', 'profile_id': 'fixture'})

        first = viewer()

        def create(source, request_id):
            ref = create_local_session(authority, first.actor, {'request_id': request_id, 'source': source,
                                                                'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
            return ref, local_receipt(db, ref.session_id)['entry']['session_id']

        def ended(target):
            row = db.get_session(target)
            return row['ended_at'] is not None, row['end_reason']

        bulk = [(f'{POLICY_PREFIX}bulk-{n}', json.dumps({'policy': {'source': 'gui'}, 'entry': {'session_id': f'bulk-{n}'}}))
                for n in range(25_000)]
        db._execute_write(lambda conn: conn.executemany('INSERT INTO state_meta(key,value) VALUES(?,?)', bulk))

        idle, idle_row = create('acp', 'idle')
        _gui, gui_row = create('gui', 'desktop')
        reset, reset_first = create('acp', 'reset')
        relabelled, relabelled_row = create('acp', 'relabelled')
        broken, broken_row = create('acp', 'malformed')
        busy, busy_row = create('acp', 'busy')
        viewed, viewed_row = create('acp', 'viewed')

        child = {**local_receipt(db, reset.session_id)['entry'], 'session_id': 'reset-child'}
        reset_local_target(db, epoch=authority.epoch, parent_session_id=reset_first, entry=child)
        assert db.get_session(reset_first)['end_reason'] == 'session_reset'
        stored = db.get_session(relabelled_row)
        db.record_gateway_session_peer(relabelled_row, source='local', session_key=stored['session_key'],
                                       chat_id=stored['chat_id'])  # the per-turn peer refresh
        stored = db.get_session(relabelled_row)
        assert (stored['source'], stored['created_source']) == ('local', 'acp')
        db._execute_write(lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?',
                                                    ('{not json', POLICY_PREFIX + broken.session_id)))
        for ref in (busy, viewed):
            reply = await first.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': ref.session_id}})
            assert 'result' in reply, reply
        authority._schedule = lambda ref: None
        await authority.submit(first.actor, Submission('queued', busy, {'text': 'later'}, 'queue'))
        # Only the busy FIFO keeps its own viewer-less state: drop the busy viewer, keep the viewed one.
        authority.sessions[busy.session_id].subscribers.clear()

        statements, receipt_keys, lineage_ids = [], [], []
        real_read_ctx = db._read_ctx

        @contextmanager
        def traced_read_ctx(*args, **kwargs):
            with real_read_ctx(*args, **kwargs) as conn:
                conn.set_trace_callback(statements.append)
                try:
                    yield conn
                finally:
                    conn.set_trace_callback(None)

        with monkeypatch.context() as tracing:  # only the tracing patches go; the gateway config patch stays
            real_receipt, real_owner = session_acp_lifecycle.local_receipt, session_acp_lifecycle.local_lineage_owner
            tracing.setattr(db, '_read_ctx', traced_read_ctx)
            tracing.setattr(session_acp_lifecycle, 'local_receipt',
                            lambda d, sid: (receipt_keys.append(sid), real_receipt(d, sid))[1])
            tracing.setattr(session_acp_lifecycle, 'local_lineage_owner',
                            lambda conn, sid: (lineage_ids.append(sid), real_owner(conn, sid))[1])

            started = time.perf_counter()
            count = session_acp_lifecycle.end_idle_acp_sessions(authority)
            elapsed = time.perf_counter() - started

            assert count == 3
            for target in (idle_row, 'reset-child', relabelled_row):
                assert ended(target) == (True, 'acp_disconnect'), target
            assert ended(busy_row) == (False, None) and ended(viewed_row) == (False, None)
            assert ended(broken_row) == (False, None), 'a malformed receipt is skipped, not fatal'
            assert ended(gui_row) == (False, None)

            prefix_scans = [s for s in statements if 'state_meta' in s and ('LIKE' in s.upper() or 'GLOB' in s.upper())]
            assert prefix_scans == [], 'no state_meta prefix scan'
            owners = {idle.session_id, reset.session_id, relabelled.session_id, broken.session_id,
                      busy.session_id, viewed.session_id}
            candidates = {idle_row, 'reset-child', relabelled_row, broken_row, busy_row, viewed_row}
            assert set(receipt_keys) <= owners, 'only ACP owners are read'
            assert set(lineage_ids) <= candidates
            assert len(receipt_keys) + len(lineage_ids) <= 3 * len(candidates)
            assert elapsed < 5, elapsed
        await settle_gateway_runtime(runner)  # the real stop path runs on the same fixtures
        assert ended(busy_row) == (False, None) and ended(viewed_row) == (False, None)
    finally:
        store.close_all_db_handles()


def test_legacy_bound_acp_target_maps_to_its_owner_when_the_receipt_has_no_lineage():
    """A bound legacy row keeps its own id and carries the owner as chat_id; its receipt may lack a lineage."""
    import json
    import sqlite3
    from gateway.session_acp_lifecycle import _acp_owner
    from hermes_state_local import POLICY_PREFIX

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE sessions(id TEXT PRIMARY KEY, chat_id TEXT)')
    conn.execute('CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)')
    conn.executemany('INSERT INTO sessions VALUES(?,?)', [
        ('legacy-row', 'owner'), ('stray', 'owner'), ('plain', 'plain'), ('orphan', 'nobody'), ('nochat', None)])
    conn.execute('INSERT INTO state_meta VALUES(?,?)',
                 (POLICY_PREFIX + 'owner', json.dumps({'entry': {'session_id': 'legacy-row'}})))
    assert _acp_owner(conn, 'legacy-row') == 'owner'
    assert _acp_owner(conn, 'stray') == 'stray', 'the owner receipt names another row'
    assert _acp_owner(conn, 'plain') == 'plain'
    assert _acp_owner(conn, 'orphan') == 'orphan', 'no receipt under chat_id'
    assert _acp_owner(conn, 'nochat') == 'nochat'
    assert _acp_owner(conn, 'missing') == 'missing'
