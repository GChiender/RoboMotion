"""In-memory feedback checks for the offline P30W preview. No transport."""
from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns

from .motion import Motion, ZERO


FRESH_NS = 150_000_000
MATCH_NS = 300_000_000
_writer = Lock()


@dataclass(frozen=True, slots=True)
class BoardState:
    """One synthetic supervisory sample, in the preview's monotonic clock."""
    epoch: str
    sample_ns: int
    group: str
    transitioning: bool
    authorized: bool
    owns_control: bool
    healthy: bool
    estop: bool
    manual_override: bool


class PreviewBuffer:
    """Single-session input history and acknowledgements. Only stores values."""
    __slots__ = ("_lock", "_used", "_rows", "_queue", "_stamp", "_serial", "_invalid")

    def __init__(self):
        self._lock = Lock()
        self._rows = []
        self._used = False
        self._queue = deque(maxlen=16)
        self._stamp = None
        self._serial = -1
        self._invalid = False

    def _claim(self):
        with self._lock:
            if self._used:
                raise RuntimeError("preview buffer cannot be reused")
            self._used = True

    def samples(self):
        with self._lock:
            return tuple(self._rows)

    def acknowledge(self, serial, axes):
        """Record every selection, even between supervisor checks. Faults stick."""
        with self._lock:
            now = monotonic_ns()
            if (type(serial) is not int or serial <= self._serial
                    or type(axes) is not tuple or len(axes) != 3
                    or any(type(v) not in (int,float) or not -1 <= v <= 1 for v in axes)
                    or len(self._queue) == self._queue.maxlen
                    or self._stamp is not None and not 0 <= now-self._stamp < FRESH_NS):
                self._invalid = True
                return False
            self._serial, self._stamp = serial, now
            self._queue.append((now, axes))
            return True

    def _drain(self):
        with self._lock:
            batch = tuple(self._queue)
            self._queue.clear()
            return self._invalid, self._stamp, batch

    def _append(self, axes):
        with self._lock:
            written = monotonic_ns()
            self._rows.append((written, axes))
            return written


class P30W(Motion):
    """A supervised preview. A live client is never accepted as a sink."""

    def __init__(self, buffer, *, state, limits, hold_ms=100):
        if type(buffer) is not PreviewBuffer or not callable(state):
            raise TypeError("expected a preview buffer and supervisor")
        super().__init__(limits=limits,hold_ms=hold_ms)
        self.__buffer = buffer
        self._state = state
        self._epoch = self._previous = self._first = None
        self._history = deque(maxlen=16)
        self._matched = False

    def __enter__(self):
        if not _writer.acquire(blocking=False):
            raise RuntimeError("preview already active")
        try:
            self.__buffer._claim()
            fault = self._guard()
            if fault:
                raise RuntimeError(fault)
            self._last_check = monotonic_ns()
            return super().__enter__()
        except BaseException:
            _writer.release()
            raise

    def _run(self):
        try:
            super()._run()
        finally:
            _writer.release()

    def _guard(self):
        s = self._state()
        if type(s) is not BoardState:
            return "board_state"
        if s.manual_override is not False:
            return "manual_override"
        if (
            type(s.epoch) is not str
            or not s.epoch.strip()
            or len(s.epoch) > 128
            or self._epoch not in (None, s.epoch)
            or type(s.group) is not str
            or s.group != "locomotion"
            or s.transitioning is not False
            or s.authorized is not True
            or s.owns_control is not True
            or s.healthy is not True
            or s.estop is not False
        ):
            return "board_state"
        invalid, selected_ns, batch = self.__buffer._drain()
        now = monotonic_ns()
        if invalid:
            return "invalid_feedback"
        if (
            type(s.sample_ns) is not int
            or not 0 <= now - s.sample_ns < FRESH_NS
            or (self._previous is not None and not 0 <= s.sample_ns - self._previous < FRESH_NS)
            or selected_ns is None
            or not 0 <= now - selected_ns < FRESH_NS
        ):
            return "stale_feedback"
        self._previous, self._epoch = s.sample_ns, s.epoch
        for stamp, selected in batch:
            if selected == ZERO:
                if self._matched:
                    return "arbiter_mismatch"
                continue
            if not self._matched and self._first is not None and stamp - self._first >= MATCH_NS:
                return "arbiter_mismatch"
            if not self._limits.allows(*selected):
                return "arbiter_mismatch"
            # Keep the earliest plausible match for repeated selections.
            # Once B is observed, an older A cannot license a return to A.
            while self._history:
                sent, axes = self._history[0]
                if 0 < stamp - sent < FRESH_NS and all(
                    (a > 0) == (b > 0) and (a < 0) == (b < 0) and abs(a - b) <= 1e-5
                    for a, b in zip(selected, axes)
                ):
                    break
                self._history.popleft()
            else:
                return "arbiter_mismatch"
            self._matched = True
        if not self._matched and self._first is not None and now - self._first >= MATCH_NS:
            return "arbiter_mismatch"
        return None

    def _write(self, axes):
        written = PreviewBuffer._append(self.__buffer, axes)
        if axes != ZERO:
            if self._first is None:
                self._first = self._last_call
            self._history.append((written, axes))
