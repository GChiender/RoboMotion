"""Monotonic single-writer requests. Preview output is local only."""

from dataclasses import dataclass
import math
import threading
from time import monotonic_ns
from .brain import clearance

ZERO = (0.0, 0.0, 0.0)
PERIOD_NS = 20_000_000
REPEAT_NS = 2 * PERIOD_NS
MAX_FRAME_NS = 100_000_000
MAX_GAP_NS = 60_000_000


@dataclass(frozen=True, slots=True)
class Limits:
    """Local request caps, in SDK input units. A zero disables that direction."""

    forward: float
    reverse: float
    lateral: float
    yaw: float

    def __post_init__(self):
        for v in (self.forward, self.reverse, self.lateral, self.yaw):
            if type(v) not in (int, float) or not 0 <= v <= 1:
                raise ValueError("each request cap must be in [0, 1]")

    def allows(self, x, y, yaw):
        if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in (x, y, yaw)):
            return False
        longitudinal = self.forward if x >= 0 else self.reverse
        if abs(x) > longitudinal or abs(y) > self.lateral or abs(yaw) > self.yaw:
            return False
        return math.hypot(x / (longitudinal or 1), y / (self.lateral or 1)) <= 1


@dataclass(frozen=True, slots=True)
class Receipt:
    frame: int | None
    capture_ns: int | None
    posted_ns: int
    call_ns: int
    returned_ns: int
    axes: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Status:
    accepted: int
    superseded: int
    sent: int
    last: Receipt | None
    reason: str | None
    closed: bool
    error: str | None
    zero_failed: bool


class Motion:
    """One session, one slot. An accepted request can be superseded before output."""

    def __init__(self, *, limits=Limits(1, 1, 1, 1), hold_ms=100):
        if type(limits) is not Limits:
            raise TypeError("expected Limits")
        if type(hold_ms) is not int or not 1 <= hold_ms <= 250:
            raise ValueError("hold_ms must be an integer in [1, 250]")
        self._hold_ns = hold_ms * 1_000_000
        self._limits = limits
        self._cv = threading.Condition()
        self._thread = None
        self._latest = self._last = self._reason = None
        self._stop_source = (None, None)
        self._stop_ns = self._accepted = self._superseded = self._sent = 0
        self._closed = self._pending = self._zero_failed = False
        self._error = None
        self._last_call = None
        self._last_check = None
        self._eligible = None

    def __enter__(self):
        with self._cv:
            if self._thread or self._reason:
                raise RuntimeError("session cannot restart")
            self._started = monotonic_ns()
            self._thread = threading.Thread(target=self._run, name="p30w-cv", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def snapshot(self):
        with self._cv:
            return Status(
                self._accepted,
                self._superseded,
                self._sent,
                self._last,
                self._reason,
                self._closed,
                self._error,
                self._zero_failed,
            )

    def submit(self, decision, *, forward=0.0, yaw=0.0):
        """Use a final ControlLoop frame. A front clearance cannot permit reverse."""
        frame, capture, allowed = clearance(decision, monotonic_ns())
        if not allowed or type(forward) not in (float, int) or not 0 < forward <= 1:
            self._halt("stop", frame, capture)
            return False
        return self.publish(frame, capture, x=forward, yaw=yaw)

    def publish(self, frame, captured_ns, *, x=0.0, y=0.0, yaw=0.0):
        """Nonblocking input. True means accepted into the slot, not executed."""
        with self._cv:
            if self._closed or self._reason or not self._thread:
                return False
            now = monotonic_ns()
            if self._expired(now):
                return False
            if (
                type(frame) is not int
                or not 0 <= frame < 2**63
                or type(captured_ns) is not int
                or not self._started <= captured_ns <= now
                or now - captured_ns >= min(MAX_FRAME_NS, self._hold_ns)
                or (self._latest and (frame <= self._latest[0] or captured_ns <= self._latest[1]))
            ):
                self._halt("invalid_frame")
                return False
            if not self._limits.allows(x, y, yaw):
                self._halt("invalid_axes")
                return False
            if not (x or y or yaw):
                self._halt("stop", frame, captured_ns)
                return False
            self._latest = (frame, captured_ns, now, (float(x), float(y), float(yaw)))
            self._superseded += self._pending
            self._pending = True
            self._accepted += 1
            self._cv.notify()
            return True

    def _expired(self, now):
        # Check before replacing a stale frame too: a late result cannot revive motion.
        if self._latest and now < self._latest[2]:
            self._halt("clock")
        elif self._latest and now - self._latest[1] >= self._lifetime():
            self._halt("vision_timeout")
        elif self._last_call is not None and now - self._last_call >= MAX_GAP_NS:
            self._halt("control_gap")
        return bool(self._reason)

    def _lifetime(self):
        # A slower camera can hold a previously emitted command between frames.
        # That never buys extra time to deliver a *new* decision.
        return min(MAX_FRAME_NS, self._hold_ns) if self._pending else self._hold_ns

    def _halt(self, reason, frame=None, capture=None):
        with self._cv:
            if not self._reason:
                self._reason, self._stop_ns = reason, monotonic_ns()
                self._stop_source = frame, capture
                self._superseded += self._pending
                self._pending = False
                self._cv.notify()

    def stop(self):
        """Request a terminal zero. No future frame can reopen this session."""
        self._halt("stop")

    def close(self, timeout=0.5):
        """Wait for the terminal request. A stuck SDK call cannot be revoked."""
        self._halt("closed")
        if not self._thread:
            self._closed = True
            return
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("writer blocked; zero unconfirmed")
        if self._error:
            raise RuntimeError(self._error)

    def _write(self, axes):
        """Preview only. No robot I/O."""

    def _guard(self):
        """Backends may veto motion. Called outside the slot lock."""

    def _wait(self):
        with self._cv:
            while not self._reason:
                if not self._latest:
                    if self._last_check is None:
                        self._cv.wait()
                        continue
                    left = self._last_check + PERIOD_NS - monotonic_ns()
                    if left <= 0:
                        return True
                    self._cv.wait(left / 1e9)
                    continue
                now = monotonic_ns()
                if self._expired(now):
                    break
                if self._last_call is None:
                    return True
                # New decisions wake the writer immediately within the 50 Hz budget.
                # Checking health does not use up a publish slot.
                due = self._eligible if self._pending else self._last_call + REPEAT_NS
                check = self._last_check + PERIOD_NS
                if now >= min(due, check):
                    return True
                wake = min(due, check, self._latest[1] + self._lifetime())
                self._cv.wait((wake - now) / 1e9)
            return False

    def _emit(self, frame, captured, posted, axes, start):
        # No device I/O or callbacks with the producer lock held.
        self._write(axes)
        result = Receipt(frame, captured, posted, start, monotonic_ns(), axes)
        with self._cv:
            self._last = result
            self._sent += 1

    def _run(self):
        try:
            while self._wait():
                fault = self._guard()
                if fault:
                    self._halt(fault)
                    break
                with self._cv:
                    start = monotonic_ns()
                    if self._expired(start):
                        break
                    self._last_check = start
                    if not self._latest or (
                        not self._pending and start < self._last_call + REPEAT_NS
                    ):
                        continue
                    request = self._latest
                    # Advance the nominal deadline, not the previous wakeup.
                    # At most half a period of credit survives a late dispatch.
                    self._eligible = max(
                        (self._eligible or start) + PERIOD_NS, start + PERIOD_NS // 2
                    )
                    # Dispatch commitment. No further guard or binding lookup
                    # may block before the already committed SDK call.
                    self._last_call, self._pending = start, False
                self._emit(*request, start)
        except BaseException as exc:
            # This is the worker thread boundary. Surface cancellations as well
            # as ordinary failures to the owner via snapshot() and close().
            with self._cv:
                self._error = type(exc).__name__
                self._halt("send_error")
        finally:
            try:
                self._emit(*self._stop_source, self._stop_ns, ZERO, monotonic_ns())
            except BaseException as exc:
                with self._cv:
                    self._error = type(exc).__name__
                    self._zero_failed = True
            finally:
                with self._cv:
                    self._closed = True
