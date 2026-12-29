"""F710 and SDK velocity selection. No network, hardware or mode operations."""
from dataclasses import asdict, dataclass
import json
import math
import time

ZERO = (0., 0., 0.)
# Same expiry as P30W-EXAMPLE cmd_arbiter.yaml. Never equate expiry with neutral.
EXPIRY_MS = 500
PERIOD_MS = 20


@dataclass(frozen=True)
class Decision:
    owner: str
    velocity: tuple
    paused: bool
    reason: str


def sample(event, now, previous):
    if not isinstance(event, (list, tuple)) or len(event) != 2:
        raise ValueError("候选必须提供采样时间与三轴速度")
    stamp, vector = event
    if type(stamp) is not int or not previous < stamp <= now:
        raise ValueError("候选时间重复、倒退或来自未来")
    if not isinstance(vector, (list, tuple)) or len(vector) != 3 or not all(
        type(v) in (float, int) and math.isfinite(v) for v in vector
    ):
        raise ValueError("无效的三轴速度")
    return stamp, tuple(vector)


class VelocityOwner:
    """Tick once per cycle, including cycles without new candidate messages.

    Input stamps and tick times use ONE monotonic clock in ms. Values are
    post-mapping candidates. The SDK input must come from a supervised task.
    In supervised mode contact_ms is the local SEND time of a distinct
    round trip already verified by the caller, never packet arrival time.
    The default mode only reproduces historical candidate-only recordings.
    """
    def __init__(self, *, supervised=False):
        if type(supervised) is not bool:
            raise ValueError("监督模式应为布尔值")
        self.supervised = supervised
        self.contact_at = self.lost_at = -1
        self.locked = supervised
        self.rearmed_at = -1
        self.now = self.pad_at = self.sdk_at = self.cutoff = -1
        self.pad = self.sdk = ZERO
        self.paused = supervised
        self.manual = False
        self.need_neutral = supervised
        self.failed = False
        self.resume_held = False

    def _pause(self):
        self.paused = True
        self.sdk = ZERO
        self.cutoff = self.now

    def _hold(self, reason):
        self._pause()
        self.need_neutral = True
        self.locked = self.supervised
        return Decision("hold", ZERO, True, reason)

    def _link_fault(self, contact_ms, disconnected):
        # Check the preceding deadline first. A delayed tick must not let a
        # new acknowledgement conceal an interval without valid authority.
        expired = (self.contact_at > self.lost_at and
                   self.now - self.contact_at >= EXPIRY_MS)
        if contact_ms is not None:
            if type(contact_ms) is not int or not self.contact_at < contact_ms <= self.now:
                raise ValueError("联系确认时间须递增，且不能来自未来")
            self.contact_at = contact_ms
        if disconnected or expired:
            self.lost_at = self.now
            return "link_lost" if disconnected else "link_timeout"
        if self.contact_at <= self.lost_at:
            return "link_unconfirmed"
        if self.now - self.contact_at >= EXPIRY_MS:
            self.lost_at = self.now
            return "link_timeout"
        return None

    def step(self, t_ms=None, *, safe=None, gamepad=None, sdk=None, resume=False, override=None,
             contact_ms=None, disconnected=False, stopped=False):
        if self.failed:
            return Decision("hold", ZERO, True, "invalid_session")
        try:
            return self._step(t_ms, safe, gamepad, sdk, resume, override,
                              contact_ms, disconnected, stopped)
        except (TypeError, ValueError, OverflowError):
            self.failed = True
            raise

    def _step(self, t_ms, safe, gamepad, sdk, resume, override,
              contact_ms, disconnected, stopped):
        if type(t_ms) is not int or t_ms <= self.now:
            raise ValueError("每个控制周期需要递增的毫秒时间")
        self.now = t_ms
        if type(safe) is not bool or type(resume) is not bool or override not in (None, "sbus", "mavlink"):
            raise ValueError("无效的控制条件")
        if type(disconnected) is not bool or type(stopped) is not bool:
            raise ValueError("断开和停稳状态须为布尔值")
        if not self.supervised and (contact_ms is not None or disconnected or stopped):
            raise ValueError("含联系确认的记录请使用 link-stop")
        link_fault = self._link_fault(contact_ms, disconnected) if self.supervised else None
        # Consume the edge even during an inhibit or a manual override.
        resume_edge = resume and not self.resume_held
        self.resume_held = resume
        # Check the previous deadline first. A fresh packet after an outage
        # must not hide the gap when the scheduler itself stopped ticking.
        pad_gap = self.pad_at >= 0 and t_ms - self.pad_at >= EXPIRY_MS
        last_authority = max(self.sdk_at, self.cutoff)
        sdk_gap = last_authority >= 0 and t_ms - last_authority >= EXPIRY_MS
        if gamepad is not None:
            self.pad_at, self.pad = sample(gamepad, t_ms, self.pad_at)
        if sdk is not None:
            self.sdk_at, self.sdk = sample(sdk, t_ms, self.sdk_at)

        if not safe or override is not None:
            return self._hold("inhibited" if not safe else override)
        if link_fault:
            return self._hold(link_fault)
        if self.pad_at < 0 or t_ms - self.pad_at >= EXPIRY_MS or (pad_gap and not self.need_neutral):
            return self._hold("pad_unavailable")
        if self.need_neutral:
            if self.pad_at <= self.cutoff or any(self.pad):
                return Decision("hold", ZERO, True, "await_neutral")
            self.need_neutral = self.manual = False
            return Decision("sdk", ZERO, True, "paused")
        if any(self.pad):
            # A neutral packet alone never clears a supervised loss latch.
            if self.locked or self.pad_at <= self.rearmed_at:
                return self._hold("await_rearm")
            self._pause()
            self.manual = True
            return Decision("gamepad", self.pad, True, "stick")

        released = self.manual
        self.manual = False
        if self.paused:
            if resume_edge and not released and (stopped or not self.supervised):
                self.paused = False
                self.cutoff = t_ms
                if self.supervised:
                    self.locked = False
                    self.rearmed_at = t_ms
            return Decision("sdk", ZERO, self.paused, "paused" if self.paused else "await_new_sdk")
        if not sdk_gap and self.sdk_at <= self.cutoff:
            return Decision("sdk", ZERO, False, "await_new_sdk")
        if sdk_gap or t_ms - self.sdk_at >= EXPIRY_MS:
            if self.supervised:
                return self._hold("sdk_timeout")
            self._pause()
            return Decision("sdk", ZERO, True, "sdk_timeout")
        return Decision("sdk", self.sdk, False, "sdk_input")


def local_cycles(poll_now):
    """Clock the local monitor even without new packets. poll_now must not block.

    A local observer supplies safe every cycle. It must not renew contact
    based on the absence of an error, or substitute remote wall-clock time.
    """
    policy = VelocityOwner(supervised=True)
    origin = due = time.monotonic_ns()
    while True:
        remaining = due - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
        now = time.monotonic_ns()
        ms = (now - origin) // 1_000_000
        # Skip missed cycles. Expiry is measured against actual elapsed time.
        due = now + PERIOD_MS * 1_000_000
        yield ms, policy.step(ms, **poll_now(ms))


def check_silence():
    """Exercise an isolated receiver. Never open a transport or send commands."""
    last = None
    reconnect = False

    def poll(ms):
        if last is not None and not reconnect:
            return {"safe": True}  # only a simulated local health observation
        return dict(safe=True, contact_ms=ms, gamepad=[ms, ZERO], sdk=[ms, (.1, 0, 0)],
                    resume=cycle == 1, stopped=cycle <= 1)

    receiver = local_cycles(poll)
    for cycle in range(3):
        ms, active = next(receiver)
    if not any(active.velocity) or active.owner != "sdk":
        raise RuntimeError("未建立本地测试初态")
    last = ms
    for ms, decision in receiver:
        if ms - last > 2 * EXPIRY_MS:
            raise RuntimeError("未按时锁停")
        if not any(decision.velocity):
            break
    if decision.reason != "link_timeout" or not decision.paused:
        raise RuntimeError("未触发失联锁停")
    reconnect = True
    for _ in range(2):
        _, after = next(receiver)
        if any(after.velocity) or not after.paused:
            raise RuntimeError("重连后出现自动续行")
    return dict(scope="local_only", nonzero_before_loss=True, loss_reason=decision.reason,
                expiry_elapsed_ms=ms-last, reconnected_velocity=after.velocity, physical_stop=None)


def replay(path, *, supervised=False):
    if __package__:
        from .gamepad import distinct, load_profile, map_axes
    else:
        from gamepad import distinct, load_profile, map_axes

    policy = VelocityOwner(supervised=supervised)
    profile = load_profile("off")
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line, object_pairs_hook=distinct)
                if not isinstance(record, dict):
                    raise ValueError("需要控制周期对象")
                if "axes" in record:
                    if "gamepad" in record:
                        raise ValueError("同一周期不能同时使用手柄候选和原始轴")
                    stamp, values = record.pop("axes")
                    record["gamepad"] = [stamp, map_axes(values, profile)]
                    if values["16"] or values["17"]:
                        # A swapped MODE layout cannot be treated as neutral.
                        record["safe"] = False
                decision = policy.step(**record)
                print(json.dumps(dict(t_ms=record["t_ms"], **asdict(decision)), allow_nan=False))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"第 {number} 行无效，回放停止：{exc}") from exc
    if policy.now < 0:
        raise ValueError("没有输入样本")
