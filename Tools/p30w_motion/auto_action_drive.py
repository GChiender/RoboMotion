"""有界、定时的原厂 SE2 速度发送。调用方提供连接、采集健康检查和本机日志。"""

from copy import copy
import math
import time

TURN_ACTION = "原地左转90度"
# Default P30W scales (x+, x-, y) = (1, .7, .4). Bracket the estimated
# squared cutoff .05 in command space. These are not measured ground speeds.
AXIS_ACTIONS = {}
for _level, _front, _back, _side in (
    ("下探", .21, .30, .52),
    ("慢速", .23, .33, .57),
    ("纯", .24, .34, .60),
    ("对照", .28, .40, .70),
):
    AXIS_ACTIONS.update({
        _level + "左横移": (0.0, _side, 0.0),
        _level + "右横移": (0.0, -_side, 0.0),
        _level + "前进": (_front, 0.0, 0.0),
        _level + "后退": (-_back, 0.0, 0.0),
    })
LEFT_CHECK_TICKS = {"短时左横移": 6, "下探左横移2秒": 20}
for _name in LEFT_CHECK_TICKS:
    AXIS_ACTIONS[_name] = AXIS_ACTIONS["下探左横移"]
SHORT_PULSES = {
    "前进短脉冲": (0.10, 0.0, 0.0),
    "后退短脉冲": (-0.10, 0.0, 0.0),
}
ACTIONS = {
    **AXIS_ACTIONS,
    "后退": (-0.10, 0.0, 0.0),
    "行进左转": (0.10, 0.0, 0.18),
    "行进右转": (0.10, 0.0, -0.18),
    **SHORT_PULSES,
}
PRE_S, MOVE_S, POST_S = 1, 2, 1
RATE_HZ = 10
ZERO = (0.0, 0.0, 0.0)
PERIOD_NS = 1_000_000_000 // RATE_HZ
SCHEDULER_LIMIT_NS = PERIOD_NS // 2
FRESH_NS = 150_000_000
ECHO_GRACE_NS = 300_000_000
# The arbiter republishes its selected input unchanged; this tolerance is for floats.
TOLERANCE = 1e-5


def move_ticks(action):
    if action in LEFT_CHECK_TICKS:
        return LEFT_CHECK_TICKS[action]
    if action in AXIS_ACTIONS:
        return 12
    return 1 if action in SHORT_PULSES else MOVE_S * RATE_HZ


def fixed_schedule(action):
    pre, post = (2, 2) if action in AXIS_ACTIONS else (PRE_S, POST_S)
    return (("pre", ZERO, pre * RATE_HZ), ("move", ACTIONS[action], move_ticks(action)),
            ("post", ZERO, post * RATE_HZ))


def same_velocity(a, b):
    return all(abs(x - y) <= TOLERANCE for x, y in zip(a, b, strict=True))


class ArbiterObservation:
    def __init__(self, single_pulse):
        self.single_pulse = single_pulse
        self.phase = None
        self.previous = ZERO
        self.target = ZERO
        self.first_send_ns = None
        self.matched = False
        self.last_sample_ns = None

    def sent(self, phase, target, stamp):
        if self.phase != phase:
            self.previous, self.target = self.target, target
            self.phase = phase
            self.first_send_ns = stamp
            self.matched = False

    def observe(self, sample, now, write):
        values = None
        stamp = None
        if sample is not None:
            stamp, x, y, yaw = sample
            if not isinstance(stamp, int) or stamp > now or not all(map(math.isfinite, (x, y, yaw))):
                raise RuntimeError("仲裁输出的时间或分量无效")
            if self.last_sample_ns is not None and stamp < self.last_sample_ns:
                raise RuntimeError("仲裁输出的接收时钟逆序")
            if now - stamp <= FRESH_NS:
                values = (x, y, yaw)
                if stamp != self.last_sample_ns:
                    write(
                        "arbiter_sample",
                        phase=self.phase or "pre",
                        receive_mono_ns=stamp,
                        x=x,
                        y=y,
                        yaw=yaw,
                    )
                self.last_sample_ns = stamp

        if self.first_send_ns is None:
            if values is not None and not same_velocity(values, ZERO):
                raise RuntimeError("开始前仲裁输出仍为非零")
            return
        if values is not None and stamp > self.first_send_ns:
            if same_velocity(values, self.target):
                if (self.single_pulse and self.phase == "move" and not self.matched
                        and stamp - self.first_send_ns >= PERIOD_NS):
                    raise RuntimeError("短脉冲在一个周期内缺少仲裁回读")
                self.matched = True
                return
            # During a transition the previous setpoint can remain visible briefly.
            if self.matched or not same_velocity(values, self.previous):
                raise RuntimeError("仲裁输出偏离本段目标")
        if self.matched or now - self.first_send_ns >= ECHO_GRACE_NS:
            raise RuntimeError("仲裁输出过期或未在 300 ms 内跟随本段目标")


def execute(action, controller, health, log, *, clock=time):
    """Record each send and the sampled arbiter output. Device and directory I/O are injected.

    Logs use the workstation monotonic clock shared with the capture. A returned SDK
    call and a matching downstream setpoint are separately recorded. A match does
    not identify the winning source or prove that the chassis has physically stopped.
    """
    if action not in ACTIONS:
        raise ValueError(f"未知补录动作 {action}")
    ticks = move_ticks(action)
    schedule = fixed_schedule(action)
    observer = ArbiterObservation(single_pulse=ticks == 1)
    seq = 0
    last_sent_ns = None
    previous_observer = None
    last_rx = None
    axis = action in AXIS_ACTIONS

    def write(event, **fields):
        log(dict(event=event, host_mono_ns=clock.monotonic_ns(), host_unix_ns=clock.time_ns(), **fields))

    def log_best_effort(event, fields):
        # A failed journal must not prevent a zero setpoint from reaching a healthy transport.
        try:
            write(event, **fields)
        except Exception:
            pass

    def sleep_until(deadline):
        remaining = deadline - clock.monotonic_ns()
        while remaining > 0:
            clock.sleep(remaining / 1e9)
            remaining = deadline - clock.monotonic_ns()

    def check_deadline(due):
        if clock.monotonic_ns() - due > SCHEDULER_LIMIT_NS:
            raise RuntimeError("发送时钟延迟超过 50 ms，已中断本次动作")

    def submit(phase, target, due=None):
        nonlocal seq, last_sent_ns, previous_observer
        seq += 1
        fields = dict(seq=seq, phase=phase, x=target[0], y=target[1], yaw=target[2])
        if phase == "abort":
            log_best_effort("send_attempt", fields)
        else:
            write("send_attempt", **fields)
        try:
            if due is not None:
                check_deadline(due)
            stamp = clock.monotonic_ns()
            controller.send(*target)
        except BaseException as exc:
            log_best_effort("send_error", dict(fields, error=type(exc).__name__, message=str(exc)))
            raise
        last_sent_ns = stamp
        if phase == "abort":
            log_best_effort("sent", fields)
        else:
            write("sent", **fields)
            if axis and phase != observer.phase:
                previous_observer = copy(observer)
            observer.sent(phase, target, stamp)

    def poll():
        nonlocal last_rx
        health()
        if not axis:
            observer.observe(controller.latest(), clock.monotonic_ns(), write)
            return
        # Never fall back to the latest frame. A single off-axis command between
        # two send ticks must invalidate the trial even if the newest echo is clean.
        rows, latest = controller.turn_arbiter_samples()
        now = clock.monotonic_ns()
        for row in rows:
            rx, x, y, yaw = row
            if rx > now or (last_rx is not None and not 0 <= rx - last_rx <= FRESH_NS):
                raise RuntimeError("纯平移仲裁逐帧接收时间不连续")
            last_rx = rx
            expected = observer
            if previous_observer is not None and rx <= observer.first_send_ns:
                expected = previous_observer
            if any(abs(value) > TOLERANCE for value, want in zip((x, y, yaw), ACTIONS[action])
                   if want == 0.0):
                write("axis_conflict", receive_mono_ns=rx, phase=expected.phase or "pre",
                      x=x, y=y, yaw=yaw)
                raise RuntimeError("纯平移仲裁串轴，已检测到非目标方向指令")
            if (expected.first_send_ns is not None and not expected.matched
                    and rx - expected.first_send_ns >= ECHO_GRACE_NS):
                raise RuntimeError("仲裁未在 300 ms 内跟随纯平移目标")
            expected.observe(row, rx, write)
        observer.observe(latest, now, write)

    start = clock.monotonic_ns()
    due = start
    try:
        for phase, target, phase_ticks in schedule:
            for _ in range(phase_ticks):
                # Preserve scheduled phase boundaries without bursts after a late tick.
                earliest = due if last_sent_ns is None else max(due, last_sent_ns + 3 * PERIOD_NS // 4)
                sleep_until(earliest)
                check_deadline(due)
                poll()
                if observer.phase is not None and phase != observer.phase and not observer.matched:
                    raise RuntimeError(f"{observer.phase} 阶段缺少仲裁回读")
                submit(phase, target, due)
                due += PERIOD_NS
                if phase == "move" and phase_ticks == 1:
                    # A fresh echo may be superseded at the stop tick. Sample once mid-pulse.
                    sleep_until(due - PERIOD_NS // 2)
                    poll()
        sleep_until(due)
        check_deadline(due)
        poll()
        if not observer.matched:
            raise RuntimeError("零速阶段缺少仲裁回读")
    except BaseException:
        # Independent of the recorder and of the normal health/arbiter gates.
        for attempt in range(6):
            if attempt:
                clock.sleep(PERIOD_NS / 1e9)
            try:
                submit("abort", ZERO)
            except Exception:
                continue
        raise
    return dict(
        action=action,
        start_mono_ns=start,
        end_mono_ns=clock.monotonic_ns(),
        arbiter_zero_observed=True,
        physical_stop_verified=False,
        send_count=seq,
    )
