"""Signed relative IMU turns using the stock velocity candidate."""

import math
from copy import copy
from dataclasses import dataclass
import re
import statistics
import time
from collections import deque

from auto_action_drive import (
    ArbiterObservation,
    ECHO_GRACE_NS,
    FRESH_NS,
    PERIOD_NS,
    SCHEDULER_LIMIT_NS,
    TURN_ACTION,
)
from auto_action_sdk import TURN_IMU_WINDOW_NS

TARGET_DEG = 90.0
TOLERANCE_DEG = 3.0
FAST_RATE = 0.25
SLOW_RATE = 0.13
TIMEOUT_S = 18.0
SLOW_AT_DEG = 70.0
STOP_AT_DEG = 89.0
STILL_RATE = 0.045  # rad/s about body Z on level ground
NS = 1_000_000_000
SETTLED_ANGLE_PROFILE = "settled_angle_v1"
SETTLED_ANGLE_V2 = "settled_angle_v2"
SETTLED_ANGLE_PROFILES = (SETTLED_ANGLE_PROFILE, SETTLED_ANGLE_V2)
# 原地左转60度_002: first zero decision +60.348°, settled tail +58.458°.
RELEASE_OFFSET_DEG = 1.89
# Directional progress lost between SDK zero decision and independent settled tail.
RELEASE_LOSSES_DEG = (1.8907692, 0.8784298)
_RELEASE_TRIALS = {
    60.0: (
        ("8e80c0b55ddf45b3882288c8300b70e1", RELEASE_LOSSES_DEG[0]),
        ("6da1c734e39a480b8968cc161fac42ce", RELEASE_LOSSES_DEG[1]),
    ),
    -60.0: (
        ("6fdb2dd9e8a149be8a7057980140ca39", 0.8243405121269234),
        ("908d6622e6774f398765d510f25eb062", 2.07257764977669),
    ),
}
FINE_RELEASE_FROM_DEG = 58.0
FINE_RELEASE_POLL_NS = 10_000_000
FINE_IMU_MAX_AGE_NS = 20_000_000
MAX_ACTIVE_EXTRA_DEG = 2.0
MAX_TRANSIENT_EXTRA_DEG = 3.5
MAX_ZERO_REBOUND_DEG = 3.5


def resolve_settled_angle(value):
    if value is False:
        return None
    if value is True:
        return SETTLED_ANGLE_PROFILE
    if isinstance(value, str) and value in SETTLED_ANGLE_PROFILES:
        return value
    raise ValueError("未知停稳角控制方案")


def validate_settled_angle(degrees, turn_rate, profile=SETTLED_ANGLE_PROFILE):
    selection = resolve_settled_angle(profile)
    if selection == SETTLED_ANGLE_PROFILE and degrees == 60 and turn_rate == 0.18:
        return
    if selection == SETTLED_ANGLE_V2 and degrees in _RELEASE_TRIALS and turn_rate == 0.18:
        return
    supported = "原地左转 +60°" if selection == SETTLED_ANGLE_PROFILE else "原地转向 ±60°"
    raise ValueError(f"停稳角标定 {selection} 仅适用于{supported}、单段 0.18 rad/s")


def settled_calibration_runs(degrees, profile):
    """Return only the independent field trials used by this signed calibration."""
    validate_settled_angle(degrees, 0.18, profile)
    trials = _RELEASE_TRIALS[degrees]
    if resolve_settled_angle(profile) == SETTLED_ANGLE_PROFILE:
        trials = trials[:1]
    return tuple(run_id for run_id, loss in trials)


def v2_release_window(degrees):
    """Return release bounds in positive progress along the requested direction."""
    validate_settled_angle(degrees, 0.18, SETTLED_ANGLE_V2)
    losses = [loss for run_id, loss in _RELEASE_TRIALS[degrees]]
    tolerance = turn_profile(degrees, 0.18).tolerance_deg
    return abs(degrees) - tolerance + max(losses), abs(degrees) + tolerance + min(losses)


@dataclass(frozen=True)
class TurnProfile:
    tolerance_deg: float
    rates: tuple[float, ...]
    slow_at_deg: float
    stop_at_deg: float


def settling_limits(tolerance):
    """Maximum heading span in degrees and bias-corrected yaw rate in rad/s."""
    return min(0.5, tolerance / 2), min(STILL_RATE, math.radians(2 * tolerance))


def _raw_settling(rows, endpoint, angle, bias, target, tolerance):
    """Require a complete, quiet raw window wholly inside or wholly outside the target band."""
    if not rows or len(rows) < 2 or rows[-1] != endpoint:
        return None
    boundary = endpoint[1] - TURN_IMU_WINDOW_NS
    if not rows[0][1] <= boundary < rows[1][1]:
        return None
    angles, rates = [], []

    def observe(yaw, gyro):
        angles.append(angle + math.degrees(math.remainder(yaw - endpoint[2], math.tau)))
        rates.append(abs(gyro - bias))

    for left, right in zip(rows, rows[1:]):
        board_gap = right[1] - left[1]
        if not 0 < board_gap <= 10_000_000 or not 0 <= right[0] - left[0] <= 20_000_000:
            return None
        if not all(map(math.isfinite, (*left[2:], *right[2:]))):
            return None
        step = math.remainder(right[2] - left[2], math.tau)
        if abs(step) > board_gap / NS + 0.02:
            return None
        if left[1] <= boundary:
            fraction = (boundary - left[1]) / board_gap
            observe(left[2] + step * fraction, left[3] + (right[3] - left[3]) * fraction)
        observe(right[2], right[3])
    low, high, peak = min(angles), max(angles), max(rates)
    span_limit, gyro_limit = settling_limits(tolerance)
    if high - low > span_limit or peak > gyro_limit:
        return None
    if not (target - tolerance <= low <= high <= target + tolerance
            or high < target - tolerance or low > target + tolerance):
        return None
    return dict(settling_raw_samples=sum(row[1] >= boundary for row in rows),
                settling_peak_abs_gyro_rad_s=peak, settling_yaw_span_deg=high - low)


def turn_profile(degrees, turn_rate=None):
    if (
        type(degrees) not in (int, float)
        or not 1 <= abs(degrees) <= TARGET_DEG
        or round(degrees, 1) != degrees
    ):
        raise ValueError("相对转角的绝对值须为 1 至 90 度，最多一位小数；左正右负")
    magnitude = abs(degrees)
    sign = math.copysign(1.0, degrees)
    if turn_rate is not None and (
        not 5 <= magnitude <= 60
        or type(turn_rate) not in (int, float)
        or not (0.05 <= turn_rate <= 0.13 or (magnitude == 60 and turn_rate == 0.18))
    ):
        raise ValueError("5 至 60 度可选 0.05 至 0.13 rad/s；仅 ±60 度额外支持单段 0.18 rad/s")
    if magnitude == TARGET_DEG:
        return TurnProfile(
            TOLERANCE_DEG, (sign * FAST_RATE, sign * SLOW_RATE), SLOW_AT_DEG, STOP_AT_DEG
        )
    # At small targets, cap travel per 100 ms control tick. The stopping lead
    # allows for one control tick and coast; settled angle is measured independently.
    slow = turn_rate if turn_rate is not None else min(0.07, math.radians(magnitude) * 0.75)
    rates = (sign * FAST_RATE, sign * slow) if magnitude > 20 and turn_rate is None else (sign * slow,)
    tolerance = min(1.0, magnitude * 0.2)
    lead = math.degrees(slow) * 0.15
    if turn_rate is not None:
        # A low-coast drive must already be inside its target band at zero send.
        # For the explicit faster ±60° trial, begin braking on entry into
        # the tolerance band; one 100 ms interval can cover about one degree.
        lead = min(lead, tolerance if turn_rate == 0.18 else tolerance * 0.75)
    return TurnProfile(
        tolerance,
        rates,
        max(0, magnitude - 15),
        magnitude - lead,
    )


def recorded_turn_rates(degrees, schedule):
    """Read the signed speeds used for this trial; they need not match today's defaults."""
    turn_profile(degrees)
    if not isinstance(schedule, dict) or "fast_yaw_rad_s" not in schedule:
        raise ValueError("转向记录缺少角速度计划")
    fast = schedule["fast_yaw_rad_s"]
    slow = schedule.get("slow_yaw_rad_s")
    rates = (slow,) if fast is None else (fast, slow)
    if any(type(rate) not in (float, int) or not 0 < math.copysign(1., degrees) * rate <= FAST_RATE
           for rate in rates):
        raise ValueError("转向计划角速度无效或方向不符")
    signed_plan = "requested_turn_rate_rad_s" in schedule
    expected_segments = 1 if abs(degrees) <= 20 or signed_plan else 2
    if len(rates) != expected_segments or (not signed_plan and abs(slow) > SLOW_RATE):
        raise ValueError("转向角速度段不符合实验范围")
    if len(rates) == 2 and abs(fast) < abs(slow):
        raise ValueError("转向收尾角速度大于首段")
    if "requested_turn_rate_rad_s" in schedule:
        requested = schedule["requested_turn_rate_rad_s"]
        if requested is None or rates != turn_profile(degrees, requested).rates:
            raise ValueError("转向速率与显式设定不符")
    return rates


def turn_name(degrees):
    turn_profile(degrees)
    return f"原地{'左' if degrees > 0 else '右'}转{abs(degrees):g}度"


def turn_degrees(action):
    """Return the signed angle for canonical trial names, including legacy +90."""
    if action == TURN_ACTION:
        return TARGET_DEG
    if not isinstance(action, str):
        return None
    match = re.fullmatch(r"原地([左右])转([1-9][0-9]?(?:\.[0-9])?)度", action)
    if match is None:
        return None
    degrees = float(match[2]) * (1 if match[1] == "左" else -1)
    if abs(degrees) > TARGET_DEG or action != turn_name(degrees):
        return None
    return degrees


class Heading:
    """Unwrap adjacent board attitudes, comparing them to integrated gyro on a short window."""

    def __init__(self):
        self.previous = None
        self.angle = 0.0
        self.angle_from_start = 0.0
        self.gyro_angle = 0.0
        self.bias = 0.0
        self.history = deque()

    def update(self, sample, now):
        host, board, yaw, gyro = sample
        if (
            not isinstance(host, int)
            or not isinstance(board, int)
            or board <= 0
            or not 0 <= now - host <= 150_000_000
            or not all(map(math.isfinite, (yaw, gyro)))
            or abs(yaw) > math.pi + 1e-6
        ):
            raise RuntimeError("IMU 航向、角速度或接收时间无效")
        if abs(gyro) > 1.0:
            raise RuntimeError("IMU 实测角速度超过本次低速转向范围")
        angle, gyro_angle = self.angle, self.gyro_angle
        if self.previous is not None:
            last_host, last_board, last_yaw, last_gyro = self.previous
            dt = (board - last_board) / NS
            if not (0 < dt <= 0.18 and 0 < host - last_host <= 180_000_000):
                raise RuntimeError("IMU 时钟停滞、逆序或采样间隔超限")
            delta = math.remainder(yaw - last_yaw, 2 * math.pi)
            if abs(delta) > 1.0 * dt + 0.02:
                raise RuntimeError("IMU 航向跳变")
            angle += delta
            gyro_angle += ((gyro + last_gyro) * 0.5 - self.bias) * dt
        while len(self.history) > 1 and self.history[1][0] < board - 800_000_000:
            self.history.popleft()
        if self.history and abs(angle - gyro_angle - self.history[0][1]) > math.radians(3.5):
            raise RuntimeError("IMU 航向变化与陀螺仪不一致")
        self.previous = sample
        self.angle, self.gyro_angle = angle, gyro_angle
        self.history.append((board, angle - gyro_angle))

    @property
    def degrees(self):
        return math.degrees(self.angle - self.angle_from_start)


def execute_turn(action, controller, health, log, *, clock=time, turn_rate=None, settled_angle=False,
                 check_edges=None):
    """A successful turn requires a signed, settled IMU angle and a final zero echo."""
    target_deg = turn_degrees(action)
    if target_deg is None:
        raise ValueError(f"未知闭环转向动作 {action}")
    settled_angle = resolve_settled_angle(settled_angle)
    if settled_angle:
        validate_settled_angle(target_deg, turn_rate, settled_angle)
        read_raw_window = getattr(controller, "turn_imu_window", None)
        if not callable(read_raw_window):
            raise RuntimeError("停稳角标定需要原始 IMU 窗口")
    profile = turn_profile(target_deg, turn_rate)
    magnitude = abs(target_deg)
    direction = math.copysign(1.0, target_deg)
    tolerance = profile.tolerance_deg
    release_calibration = {"release_offset_deg": RELEASE_OFFSET_DEG}
    if settled_angle == SETTLED_ANGLE_V2:
        losses = [loss for run_id, loss in _RELEASE_TRIALS[target_deg]]
        window_low, window_high = v2_release_window(target_deg)
        release_calibration = dict(
            release_loss_min_deg=min(losses), release_loss_max_deg=max(losses),
            release_window_low_deg=window_low, release_window_high_deg=window_high,
            release_window_status=None, release_window_margin_deg=None,
            release_window_basis="directional_progress_deg", release_progress_deg=None,
            release_poll_period_ms=FINE_RELEASE_POLL_NS / 1e6,
            release_decision_tick=None, release_sample_age_ms=None,
        )
    span_limit, gyro_limit = settling_limits(tolerance)
    heading = Heading()
    observer = ArbiterObservation(single_pulse=False)
    previous_observer = None
    drain_arbiter = getattr(controller, "turn_arbiter_samples", None)
    last_delivered = None
    start = clock.monotonic_ns()
    due = start
    next_send_due = start
    seq = 0
    count_sent = 0
    baseline_start = None
    baseline_rates = []
    baseline_angles = []
    reference = None
    reference_gyro = 0.0
    stage = "pre"
    highest = milestone = 0.0
    progress_time = start
    startup_lag_samples = []
    still_on_first_tick = False
    still_since = None
    still_min = still_max = 0.0
    zero_request_deg = zero_sent_ns = None
    release_board_ns = None
    raw_settling = None
    still_in_band = None

    def log_event(event, **fields):
        log(
            dict(event=event, host_mono_ns=clock.monotonic_ns(), host_unix_ns=clock.time_ns(), **fields)
        )

    def best_effort(event, **fields):
        try:
            log_event(event, **fields)
        except Exception:
            pass

    def log_arbiter(event, phase, **fields):
        log_event(event, phase="move" if phase in ("fast", "slow") else phase, stage=phase, **fields)

    def check_deadline():
        if clock.monotonic_ns() - due > SCHEDULER_LIMIT_NS:
            raise RuntimeError("发送时钟延迟超过 50 ms")

    def send(which):
        nonlocal seq, count_sent, previous_observer, zero_sent_ns
        rate = {"pre": 0.0, "fast": profile.rates[0], "slow": profile.rates[-1], "post": 0.0, "abort": 0.0}[which]
        target = (0.0, 0.0, rate)
        seq += 1
        phase = "move" if rate else which
        fields = dict(seq=seq, phase=phase, stage=which, x=0.0, y=0.0, yaw=rate)
        emit = best_effort if which == "abort" else log_event
        emit("send_attempt", **fields)
        try:
            if rate and check_edges is not None:
                check_edges()
            if which != "abort":
                check_deadline()
            stamp = clock.monotonic_ns()
            if (rate and settled_angle == SETTLED_ANGLE_V2 and highest >= FINE_RELEASE_FROM_DEG
                    and stamp - heading.previous[0] > FINE_IMU_MAX_AGE_NS):
                raise RuntimeError("非零指令提交前细分回零 IMU 读数已过期")
            controller.send(*target)
            if which == "post" and zero_sent_ns is None:
                zero_sent_ns = stamp
        except BaseException as exc:
            best_effort("send_error", **fields, error=type(exc).__name__, message=str(exc))
            raise
        count_sent += 1
        emit("sent", **fields)
        if which != "abort" and which != observer.phase:
            # An arbiter callback can arrive between the last drain and this send.
            # Its receive timestamp, not the next control tick, selects the applicable phase.
            previous_observer = copy(observer)
            observer.sent(which, target, stamp)
        return stamp

    def result(settled):
        degrees = heading.degrees if reference is not None else None
        report = dict(
            action=action,
            start_mono_ns=start,
            end_mono_ns=clock.monotonic_ns(),
            target_yaw_deg=target_deg,
            target_tolerance_deg=tolerance,
            measured_yaw_deg=degrees,
            error_deg=None if degrees is None else degrees - target_deg,
            first_imu_board_ns=reference[1] if reference is not None else None,
            last_imu_board_ns=heading.previous[1] if heading.previous is not None else None,
            gyro_bias_rad_s=heading.bias if reference is not None else None,
            imu_settled=settled,
            arbiter_zero_observed=settled,
            physical_stop_verified=False,
            send_count=count_sent,
        )
        if settled_angle:
            report.update(
                control_profile=settled_angle, **release_calibration,
                zero_request_yaw_deg=zero_request_deg, first_post_zero_send_ns=zero_sent_ns,
                release_board_ns=release_board_ns,
                peak_yaw_deg=direction * highest if reference is not None else None,
            )
            if raw_settling is not None:
                report.update(raw_settling)
        return report

    try:
        while True:
            fine_poll = due < next_send_due
            remaining = due - clock.monotonic_ns()
            if remaining > 0:
                clock.sleep(remaining / NS)
                if settled_angle == SETTLED_ANGLE_V2 and clock.monotonic_ns() < due:
                    continue
            check_deadline()
            if clock.monotonic_ns() - start >= TIMEOUT_S * NS:
                raise RuntimeError("原地转向超时")
            if check_edges is not None:
                check_edges()
            # Disk-backed capture/camera checks precede every possible nonzero send.
            # An intermediate IMU/arbiter observation can only request the first zero.
            if not fine_poll:
                health()
            sample = controller.latest_imu()
            if drain_arbiter is None:
                echo = controller.latest()
                delivered = ()
            else:
                delivered, echo = drain_arbiter()
            now = clock.monotonic_ns()
            check_deadline()
            for row in delivered:
                rx = row[0]
                if rx > now or (
                    last_delivered is not None and not 0 <= rx - last_delivered <= FRESH_NS
                ):
                    raise RuntimeError("仲裁逐帧接收时间不连续")
                last_delivered = rx
                expected = observer
                if previous_observer is not None and rx <= observer.first_send_ns:
                    expected = previous_observer
                if (
                    expected.first_send_ns is not None
                    and not expected.matched
                    and rx - expected.first_send_ns >= ECHO_GRACE_NS
                ):
                    raise RuntimeError("仲裁未在 300 ms 内跟随转向目标")
                expected.observe(row, rx, log_arbiter)
            # Also check live freshness and command-following timeout when the queue is quiet.
            observer.observe(echo, now, log_arbiter)
            near_release = (settled_angle == SETTLED_ANGLE_V2 and stage == "slow"
                            and highest >= FINE_RELEASE_FROM_DEG)
            if near_release and (sample is None or not 0 <= now - sample[0] <= FINE_IMU_MAX_AGE_NS):
                raise RuntimeError("细分回零期间缺少新鲜的 IMU 航向数据")
            if sample is None:
                if baseline_start is not None or now - start >= 500_000_000:
                    raise RuntimeError("缺少新鲜的 IMU 航向数据")
            elif not (near_release and sample == heading.previous):
                heading.update(sample, now)
                host, board, yaw, gyro = sample
                angle = heading.degrees
                log_event(
                    "turn_imu",
                    stage=stage,
                    receive_mono_ns=host,
                    board_ns=board,
                    yaw_rad=yaw,
                    gyro_z_rad_s=gyro,
                    measured_yaw_deg=angle if reference is not None else None,
                )
                if stage == "pre":
                    if baseline_start is None:
                        baseline_start = (host, board)
                    baseline_rates.append(gyro)
                    baseline_angles.append(heading.angle)
                    if abs(gyro) > STILL_RATE or max(baseline_angles) - min(
                        baseline_angles
                    ) > math.radians(min(1.0, tolerance)):
                        raise RuntimeError("开场 1 秒 IMU 基准期间机身仍在转动")
                    if min(host - baseline_start[0], board - baseline_start[1]) >= NS:
                        if not observer.matched:
                            raise RuntimeError("开场缺少零速仲裁回读")
                        heading.angle_from_start = heading.angle
                        reference_gyro = heading.gyro_angle
                        heading.bias = sum(baseline_rates) / len(baseline_rates)
                        log_event(
                            "turn_reference",
                            receive_mono_ns=host,
                            board_ns=board,
                            yaw_rad=yaw,
                            gyro_bias_rad_s=heading.bias,
                        )
                        reference = sample
                        stage = "fast" if len(profile.rates) == 2 else "slow"
                        progress_time = now
                else:
                    progress = angle * direction
                    highest = max(highest, progress)
                    if (settled_angle == SETTLED_ANGLE_V2 and stage == "slow"
                            and progress >= FINE_RELEASE_FROM_DEG and now - host > FINE_IMU_MAX_AGE_NS):
                        raise RuntimeError("细分回零期间缺少新鲜的 IMU 航向数据")
                    if settled_angle:
                        if progress > magnitude + MAX_TRANSIENT_EXTRA_DEG:
                            raise RuntimeError("实测转角超过停稳角标定的过冲上限")
                    elif progress > magnitude + tolerance:
                        raise RuntimeError("实测转角超过目标容差")
                    reverse_limit = (MAX_ZERO_REBOUND_DEG if settled_angle and stage == "post"
                                     else min(2.0, tolerance))
                    if highest - progress > reverse_limit:
                        raise RuntimeError("IMU 检测到反向旋转")
                    if stage in ("fast", "slow"):
                        if progress >= milestone + min(0.75, magnitude * 0.15):
                            milestone, progress_time = progress, now
                        if now - progress_time >= 1_500_000_000:
                            raise RuntimeError("指令发出后 IMU 未观察到持续转向")
                        next_stage = stage
                        stop_at = profile.stop_at_deg
                        if settled_angle == SETTLED_ANGLE_V2:
                            stop_at = (window_low + window_high) / 2
                        elif settled_angle == SETTLED_ANGLE_PROFILE:
                            # Choose the nearer of adjacent 10 Hz release ticks using only the
                            # present IMU rate. Cap the lead during gait-induced gyro spikes.
                            forward_rate = max(0.0, min(gyro - heading.bias, turn_rate * 1.3))
                            lead = math.degrees(forward_rate) * PERIOD_NS / (2 * NS)
                            stop_at = magnitude + min(MAX_ACTIVE_EXTRA_DEG, RELEASE_OFFSET_DEG - lead)
                        elif turn_rate == 0.18:
                            elapsed = (board - reference[1]) / NS
                            gyro_delta = gyro - heading.bias
                            speed = max(0.0, math.degrees(gyro_delta * direction))
                            if 0.05 <= elapsed <= 0.14:
                                still_on_first_tick = abs(gyro_delta) <= gyro_limit and abs(progress) <= 0.1
                            if 0.6 <= elapsed <= 1.2 and speed > 1.0:
                                # At 0.18, the stock 10 ms smoother enables wheel commands
                                # after ~150 ms at startup, but only ~20 ms of gated output
                                # remains after zero. The initial stand delay is not coast.
                                gate_asymmetry_s = 0.13 if still_on_first_tick else 0.0
                                braking_lag = elapsed - progress / speed - gate_asymmetry_s
                                startup_lag_samples.append(max(0.0, min(0.25, braking_lag)))
                            if startup_lag_samples:
                                braking_s = statistics.median(startup_lag_samples)
                                stop_at = magnitude - speed * (braking_s + PERIOD_NS / (2 * NS))
                        if progress >= stop_at:
                            next_stage = "post"
                        elif stage == "fast" and progress >= profile.slow_at_deg:
                            next_stage = "slow"
                        if stage != next_stage and not observer.matched:
                            raise RuntimeError("角速度切换前缺少仲裁确认")
                        if settled_angle and next_stage == "post":
                            zero_request_deg = angle
                            release_board_ns = board
                            if settled_angle == SETTLED_ANGLE_V2:
                                # Preserve the original left profile's inclusive upper bound.
                                inside = progress < window_high or (direction > 0 and progress == window_high)
                                release_calibration.update(
                                    release_progress_deg=progress,
                                    release_window_status="in_window" if inside else "missed_above_window",
                                    release_window_margin_deg=min(progress - window_low, window_high - progress),
                                    release_decision_tick="fine_poll" if fine_poll else "command_tick",
                                    release_sample_age_ms=(now - host) / 1e6,
                                )
                            log_event(
                                "turn_release", control_profile=settled_angle,
                                board_ns=board, receive_mono_ns=host, measured_yaw_deg=angle,
                                release_threshold_deg=direction * stop_at, **release_calibration,
                            )
                        stage = next_stage
                    elif stage == "post":
                        in_band = abs(angle - target_deg) <= tolerance
                        if (
                            (in_band or settled_angle)
                            and abs(gyro - heading.bias) <= gyro_limit
                            and observer.matched
                        ):
                            if still_since is None or (settled_angle and in_band != still_in_band):
                                still_since = (host, board)
                                still_min = still_max = angle
                                still_in_band = in_band
                            still_min, still_max = min(still_min, angle), max(still_max, angle)
                            if still_max - still_min > span_limit:
                                still_since = None
                            elif (min(host - still_since[0], board - still_since[1]) >= TURN_IMU_WINDOW_NS
                                  and (not settled_angle or min(now - zero_sent_ns,
                                                               board - release_board_ns) >= NS)):
                                if settled_angle:
                                    raw_settling = _raw_settling(
                                        read_raw_window(board), sample, angle, heading.bias, target_deg, tolerance,
                                    )
                                if not settled_angle or raw_settling is not None:
                                    if not in_band:
                                        raise RuntimeError("IMU 停稳角超出目标容差")
                                    integrated = math.degrees(heading.gyro_angle - reference_gyro)
                                    if magnitude < TARGET_DEG and abs(integrated - angle) > tolerance * 1.5:
                                        raise RuntimeError("转向终点航向变化与陀螺仪积分不一致")
                                    report = result(True)
                                    log_event("turn_complete", **report)
                                    return report
                        else:
                            still_since = None
            first_zero = stage == "post" and zero_sent_ns is None
            near_release = (settled_angle == SETTLED_ANGLE_V2 and stage == "slow"
                            and highest >= FINE_RELEASE_FROM_DEG)
            if not fine_poll or first_zero:
                stamp = send(stage)
                # Every positive v2 send establishes the next 100 ms deadline, including
                # the last coarse tick before fine polling starts. Never catch up a delay.
                if settled_angle == SETTLED_ANGLE_V2 and (stage == "slow" or first_zero):
                    next_send_due = stamp + PERIOD_NS
                else:
                    next_send_due = due + PERIOD_NS
            due = next_send_due
            if near_release:
                due = min(due, clock.monotonic_ns() + FINE_RELEASE_POLL_NS)
    except BaseException as exc:
        # No further motion attempts; journal and IMU faults must not block a healthy zero channel.
        for index in range(6):
            if index:
                clock.sleep(PERIOD_NS / NS)
            try:
                send("abort")
            except Exception:
                pass
        best_effort("turn_incomplete", **result(False), reason=str(exc) or type(exc).__name__)
        raise
