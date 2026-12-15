"""Reopen the identity of an unresolved offline action, with no resume operation."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import sys

from patrol30.dispatch import Dispatch, engine

MAX_GAP_MS = sys.modules['interlocks'].MAX_GAP_MS


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Proof:
    """Retain separately at the source. Never generate this from an untrusted file on restart."""
    digest: str
    cursor: int
    pending: str
    last_ms: int


def save(dispatch, path):
    """Snapshot a single offline runner. Preserve the source adapter identity independently."""
    dispatch.snapshot(path)
    row, = dispatch._graph.db.execute('SELECT state FROM sessions')
    state = json.loads(row[0])
    return Proof(sha256(Path(path).read_bytes()).hexdigest(), dispatch._index,
                 dispatch._active, state['guard']['last_ms'])


def _restore_identity(graph, proof):
    db = graph.db
    require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'SQLite')
    (key, digest, encoded, opened), = db.execute('SELECT mission,digest,state,open FROM sessions')
    state = json.loads(encoded)
    route = graph.config['route']
    idx = proof.cursor
    require(key == graph.key == state['key'] and opened == 1 and
            digest == engine.footprint(graph.config) and
            all(engine.dump(state[k]) == engine.dump(v) for k, v in graph.config.items()), 'mission')
    require(type(idx) is int and 0 <= idx < len(route) and type(state['cursor']) is int and
            state['cursor'] == idx and state['active'] == proof.pending == f'{key}:0:{idx}' and
            state['queue'] == route[idx:] and type(state['epoch']) is int and state['epoch'] == 0 and
            state['terminal'] is None and not any(state[k] for k in ('paused','cancel','suspended','passed'))
            and 'pending_fb' not in state and 'replace' not in state, 'unresolved action')
    guard = state['guard']
    require(guard['fault'] == state['fault'] == 'lost_connected' and
            guard['last_ms'] == proof.last_ms and type(guard['last_ms']) is int and
            guard['checkpoint_version'] == sys.modules['interlocks'].CHECKPOINT_VERSION and
            guard['visit'] is None and not guard['crossing'], 'fault')
    # Check the complete dispatch ledger against the task cursor and the last accepted action.
    expected, active, previous, review, started = 0, None, None, False, None
    for mission, event, raw in db.execute('SELECT mission,event,answer FROM events ORDER BY rowid'):
        row = json.loads(raw)
        ms = row['t_ms']
        require(mission == row['mission'] == key and type(ms) is int and
                (ms == 0 if previous is None else 0 < ms - previous <= MAX_GAP_MS) and
                row['offline'] is True and row['event_id'] == event == f't{ms}', 'event')
        previous = ms
        status = row['status']
        if status == 'REVIEW':
            require(active and row['reason'] == 'lost_connected' and row['effects'] == ['STOP','ALERT']
                    and 'action_id' not in row and 'feedback' not in row, 'review')
            review = True
        elif review:
            raise ValueError('release after loss')
        elif status == 'ACCEPTED':
            active_id = f'{key}:0:{expected}'
            require(active is None and row['action_id'] == active_id and row['action'] == route[expected]
                    and row['effects'] == ['EXECUTE'], 'acceptance')
            active, started = active_id, ms
        elif status == 'RUNNING':
            require(active and active == row['action_id'] and not row['effects'], 'running')
        elif status == 'STEP_DONE':
            fb = row['feedback']
            require(active and fb['action_id'] == active and fb['success'] and fb['stopped']
                    and fb['robot'] == 'P30W' and fb['error_m'] <= .08 and fb['error_deg'] <= 5, 'receipt')
            expected += 1
            active = None
        else:
            require(status == 'QUEUED' and ms == 0 and row['model']['command']['steps'] == route, 'plan')
        require(row['cursor'] == expected, 'cursor')
    require(review and previous == proof.last_ms and active == proof.pending and
            started == state['started_ms'] and idx == expected, 'checkpoint')


class _ReviewEngine:
    """Accept only a duplicate of the current tick or a new observation. No feedback path."""
    def __init__(self, graph, proof, now):
        self._graph = graph
        self.key, self.db = graph.key, graph.db
        self.proof = proof
        self.last_ms = proof.last_ms
        self.now = now

    def step(self, tick):
        require(set(tick) == {'obs','models'}, 'observation only')
        ms = tick['obs']['t_ms']
        duplicate = ms == self.last_ms
        require(type(ms) is int and (duplicate or self.now <= ms <= self.last_ms + MAX_GAP_MS), 'clock')
        if duplicate:
            token, = self.db.execute('SELECT digest FROM events WHERE mission=? AND event=?',
                                     (self.key,f't{ms}')).fetchone()
            require(token == engine.footprint(engine.Tick.model_validate(tick).model_dump()), 'conflicting duplicate')
        result = self._graph.step(tick)
        if duplicate:
            require(result['status'] == 'DUPLICATE' and not result['effects'] and
                    result['prior_status'] == 'REVIEW', 'unexpected duplicate')
        else:
            require(result['status'] == 'REVIEW' and result['reason'] == 'lost_connected' and
                    result['effects'] == ['STOP','ALERT'] and result['cursor'] == self.proof.cursor and
                    'feedback' not in result and 'action_id' not in result, 'release refused')
            self.last_ms, self.now = ms, ms + 1
        return result

    def close(self):
        self._graph.close()


class _Review:
    def __init__(self, dispatch, proof, now):
        dispatch._graph = _ReviewEngine(dispatch._graph, proof, now)
        dispatch._index = proof.cursor
        # Keep Dispatch._active empty. Only the displayed past action gets its old ID.
        self._dispatch = dispatch
        self._proof = proof

    def tick(self, *args, **kwargs):
        result = self._dispatch.tick(*args, **kwargs)
        require(result['index'] == self._proof.cursor and not result['permit'] and
                not result['complete'] and result['action_id'] is None, 'unexpected adapter state')
        return dict(result, action_id=self._proof.pending)

    def snapshot(self, path):
        self._dispatch.snapshot(path)

    def close(self):
        self._dispatch.close()


def restore(job, counts, path, proof, now):
    """Validate before returning a review-only session. Original SQLite file is never opened for writes."""
    require(isinstance(proof, Proof), 'proof')
    require(type(now) is int and type(proof.last_ms) is int and
            0 <= now - proof.last_ms <= MAX_GAP_MS, 'stale')
    source = Path(path)
    require(source.is_file() and not source.is_symlink(), 'snapshot')
    raw = source.read_bytes()
    require(sha256(raw).hexdigest() == proof.digest, 'digest')
    dispatch = Dispatch(job, ':memory:', counts)
    try:
        dispatch._graph.db.deserialize(raw)
        _restore_identity(dispatch._graph, proof)
        return _Review(dispatch, proof, now)
    except (ValueError, TypeError, KeyError, IndexError, sqlite3.Error) as error:
        dispatch.close()
        raise ValueError('inconsistent checkpoint') from error
