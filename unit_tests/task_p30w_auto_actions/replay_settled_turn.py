"""Replay the sealed +60° / 0.18 trial through execute_turn. No robot or SDK transport."""

import argparse
import bisect
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_drive import PERIOD_NS
from auto_action_sdk import CODEC, decode_imu_heading
from auto_action_turn import execute_turn, settling_limits

NS = 1_000_000_000
MS = 1_000_000
DONOR_HORIZON = 1 * NS


class Trace:
    def __init__(self, path, *, tail_summary=None):
        self.path = path
        meta = json.loads((path / "trial.json").read_text())
        journal = [json.loads(line) for line in (path / "commands.jsonl").read_text().splitlines()]
        if tail_summary is None:
            review = json.loads((path / "停稳独立复核_0.18.json").read_text())
        else:
            if tail_summary["status"] != "observed":
                raise ValueError(f"独立停稳窗不可用: {tail_summary}")
            review = dict(run_uuid=tail_summary["run_uuid"],
                          tail_approximately_5s_after_handback=dict(
                              start_board_ns=tail_summary["window"]["start_board_ns"],
                              end_board_ns=tail_summary["window"]["end_board_ns"],
                              median_yaw_deg=tail_summary["measured_yaw_deg"]),
                          source_files={"latentos/imu": [n for n in tail_summary["source_files"]
                                                         if n.startswith(meta["source"] + "/raw/")]})
        if meta["run_uuid"] != review["run_uuid"] or meta["schedule"]["requested_turn_rate_rad_s"] != 0.18:
            raise ValueError("需要匹配的 60 度 / 0.18 试次与停稳复核")
        self.uuid = meta["run_uuid"]
        self.start = meta["result"]["start_mono_ns"]
        self.observed = meta["result"]
        self.observed_reason = meta["reason"]
        self.imu = {}
        self.echo = {}
        self.sent = {}
        for event in journal:
            tick = round((event["host_mono_ns"] - self.start) / PERIOD_NS)
            if event["event"] == "turn_imu":
                self.imu[tick] = tuple(event[k] for k in ("receive_mono_ns", "board_ns", "yaw_rad", "gyro_z_rad_s"))
            elif event["event"] == "arbiter_sample":
                sample = tuple(event[k] for k in ("receive_mono_ns", "x", "y", "yaw"))
                observed = self.echo.setdefault(tick, [])
                if not observed or observed[-1] != sample:
                    observed.append(sample)
            elif event["event"] == "sent":
                self.sent[tick] = event["yaw"]
            elif event["event"] == "turn_reference":
                self.ref_yaw = event["yaw_rad"]
                self.ref_board = event["board_ns"]
        self.drive_tick = next(k for k, v in self.sent.items() if v)
        self.original_stop = next(k for k, v in self.sent.items() if k > self.drive_tick and not v)
        self.cut = self.imu[self.original_stop][1]
        self.tail_window = [review["tail_approximately_5s_after_handback"][key]
                            for key in ("start_board_ns", "end_board_ns")]
        self.expected_tail = review["tail_approximately_5s_after_handback"]["median_yaw_deg"]
        self.ts, self.yaws, self.gyros = [], [], []
        session = path.parent.parent
        sys.path.insert(0, os.environ.get("P30_SDK", str(CODEC)))
        # Intersect the sealed trial and named native shards by board timestamp; the journal's
        # initial stationary observations can precede the first shard named for the post-run review.
        files = [path / "data/raw.jsonl.gz", *(session / n for n in review["source_files"]["latentos/imu"])]
        by_board = {}
        host_by_board = {}
        for file in files:
            with gzip.open(file, "rt") as f:
                for line in f:
                    _, rx, topic, payload = json.loads(line)
                    if topic != "latentos/imu":
                        continue
                    board, yaw, gyro = decode_imu_heading(bytes.fromhex(payload))
                    if self.imu[min(self.imu)][1] <= board <= self.tail_window[-1]:
                        if board in by_board and by_board[board] != (yaw, gyro):
                            raise ValueError("同一板端时间有不一致的 IMU")
                        by_board[board] = (yaw, gyro)
                        host_by_board.setdefault(board, rx)
        self.ts = sorted(by_board)
        self.hosts = [host_by_board[b] for b in self.ts]
        self.yaws = [by_board[b][0] for b in self.ts]
        self.gyros = [by_board[b][1] for b in self.ts]
        if max(b - a for a, b in zip(self.ts, self.ts[1:])) > 10 * MS:
            raise ValueError("原始 IMU 存在大于 10 ms 缺口")
        for _, board, yaw, gyro in self.imu.values():
            if (yaw, gyro) != by_board.get(board):
                raise ValueError("在线控制样本与实录 IMU 不符")

    def sample(self, board):
        j = bisect.bisect_left(self.ts, board)
        if j < len(self.ts) and self.ts[j] == board:
            return self.yaws[j], self.gyros[j]
        if not 0 < j < len(self.ts):
            raise ValueError("采样时间超出原始记录")
        w = (board - self.ts[j - 1]) / (self.ts[j] - self.ts[j - 1])
        yaw = self.yaws[j - 1] + w * math.remainder(self.yaws[j] - self.yaws[j - 1], 2 * math.pi)
        gyro = self.gyros[j - 1] + w * (self.gyros[j] - self.gyros[j - 1])
        return yaw, gyro

    def donors(self, at, count):
        # Every donor's one-second future ends before the withheld interval. Only the previous
        # 300 ms of yaw increments and gyro are used to score gait phase at the fork.
        offsets = range(-300 * MS, 1, 25 * MS)
        def features(b):
            origin = self.sample(b)[0]
            values = [self.sample(b + dt) for dt in offsets]
            return [(math.remainder(y - origin, 2 * math.pi), 0.1 * g) for y, g in values]
        query = features(at)
        scores = []
        first = self.imu[self.drive_tick][1] + 2 * NS
        for b in range(first, at - DONOR_HORIZON, 10 * MS):
            distance = sum((y - yy)**2 + (g - gg)**2 for (y, g), (yy, gg) in zip(query, features(b)))
            scores.append((distance, b))
        picked = []
        for _, b in sorted(scores):
            if all(abs(p - b) >= DONOR_HORIZON for p in picked):
                picked.append(b)
                if len(picked) == count:
                    return picked
        if not picked:
            raise ValueError("没有足够历史驱动数据可用于预测")
        return picked


class ReplayClock:
    def __init__(self, start):
        self.start = self.now = start

    def monotonic_ns(self):
        return self.now

    def time_ns(self):
        return self.now  # Offline placeholder; all timing uses monotonic/board clocks.

    def sleep(self, seconds):
        self.now += round(seconds * NS)

    @property
    def tick(self):
        return round((self.now - self.start) / PERIOD_NS)


class ReplayTransport:
    def __init__(self, trace, clock, donor, tail_gain):
        self.trace, self.clock = trace, clock
        self.donor, self.gain = donor, tail_gain
        self.moves = []
        self.stop = None
        self.cut_yaw = None
        self.diverged = False
        self.last = 0.0
        self.last_sample = None
        self.window_requests = []

    def turn_arbiter_samples(self):
        if not self.diverged and self.clock.tick in self.trace.echo:
            rows = self.trace.echo[self.clock.tick]
        else:
            # No physical arbiter can witness a hypothetical request. Model an echo on
            # the next tick and exercise the same production freshness/following path.
            rows = [(self.clock.now - MS, 0., 0., self.last)]
        return rows, rows[-1]

    def moving(self, board):
        t = self.trace
        if board <= t.cut:
            return t.sample(board)
        dt = board - t.cut
        if dt > DONOR_HORIZON:
            raise RuntimeError("超出预先确定的持续驱动预测时域")
        yaw, gyro = t.sample(self.donor + dt)
        return t.sample(t.cut)[0] + math.remainder(yaw - t.sample(self.donor)[0], 2 * math.pi), gyro

    def braking(self, dt):
        t = self.trace
        yaw, gyro = t.sample(t.cut + dt)
        bias = t.observed["gyro_bias_rad_s"]
        return (self.cut_yaw + self.gain * math.remainder(yaw - t.sample(t.cut)[0], 2 * math.pi),
                bias + self.gain * (gyro - bias))

    def latest_imu(self):
        t, k = self.trace, self.clock.tick
        if not self.diverged and k in t.imu:
            self.last_sample = t.imu[k]
        elif k < min(t.imu):
            return None
        else:
            due = t.cut + (k - t.original_stop) * PERIOD_NS
            # Shift the native donor/stop sample clock to the corresponding branch.
            # No controller callback receives a sample acquired after this tick.
            shift = t.cut - self.donor if self.stop is None else self.stop - t.cut
            native = t.ts[bisect.bisect_right(t.ts, due - shift) - 1]
            board = native + shift
            yaw, gyro = self.moving(board) if self.stop is None else self.braking(board - self.stop)
            self.last_sample = self.clock.now - 2 * MS - (due - board), board, yaw, gyro
        return self.last_sample

    def turn_imu_window(self, end_board_ns):
        # The terminal controller asks only after >=1s of braking. Replay native cadence,
        # sample count and jitter; use the reconstructed gain/offset only for the alternative trajectory.
        if self.stop is None or end_board_ns - self.stop < 500 * MS:
            return ()
        t = self.trace
        shift = self.stop - t.cut
        lo = bisect.bisect_right(t.ts, end_board_ns - shift - 500 * MS) - 1
        hi = bisect.bisect_right(t.ts, end_board_ns - shift)
        host, board, yaw, gyro = self.last_sample
        if lo < 0 or end_board_ns != board:
            raise ValueError("回放停稳窗时间无效")
        rows = []
        for b in t.ts[lo:hi]:
            virtual = b + shift
            y, g = self.braking(virtual - self.stop)
            rows.append((host - (board - virtual), virtual, y, g))
        if not rows or rows[-1] != (host, board, yaw, gyro):
            raise ValueError("原生样本窗与在线控制样本不一致")
        self.window_requests.append(end_board_ns)
        return tuple(rows)

    def send(self, x, y, yaw):
        rate = math.copysign(.18, self.trace.observed["target_yaw_deg"])
        if x or y or yaw not in (0., rate) or (yaw and self.stop is not None):
            raise RuntimeError("本次回放只支持指定方向的单段驱动及持续回零")
        k = self.clock.tick
        if yaw:
            self.moves.append(k)
        elif self.moves and self.stop is None:
            self.stop, self.cut_yaw = self.last_sample[1:3]
        if yaw != self.trace.sent.get(k, 0.):
            self.diverged = True
        self.last = yaw


def replay(trace, donor, gain, candidate):
    # 2 ms dispatch offset covers recorded callback timing jitter. The IMU tuples and
    # receive-clock deltas up to the branch remain the exact tuples consumed by the original host controller.
    clock = ReplayClock(trace.start + 2 * MS)
    io = ReplayTransport(trace, clock, donor, gain)
    events = []
    args = dict(clock=clock, turn_rate=0.18)
    if candidate:
        args["settled_angle"] = True
    try:
        result = execute_turn("原地左转60度", io, lambda: None, events.append, **args)
        reason = None
    except RuntimeError as exc:
        reason = str(exc)
        result = next(e for e in reversed(events) if e["event"] == "turn_incomplete")
    if io.stop is None:
        raise RuntimeError(f"未到达回零边沿: {reason}")
    def relative(yaw):
        return math.degrees(math.remainder(yaw - trace.ref_yaw, 2 * math.pi))
    tail = [relative(io.braking(t - trace.cut)[0]) for t in trace.ts if trace.tail_window[0] <= t <= trace.tail_window[1]]
    peak = max(relative(io.braking(t - trace.cut)[0]) for t in trace.ts if trace.cut <= t <= trace.tail_window[1])
    cutoff_gyro = io.moving(io.stop)[1]
    confirmation = None
    if result["imu_settled"]:
        end = result["last_imu_board_ns"] - io.stop
        begin = end - 500 * MS
        native = [b - trace.cut for b in trace.ts if begin < b - trace.cut < end]
        if begin < 0 or not native:
            raise ValueError("停稳确认缺少完整制动数据窗口")
        samples = [io.braking(dt) for dt in [begin, *native, end]]
        angles = [relative(y) for y, _ in samples]
        max_gyro = max(abs(g - result["gyro_bias_rad_s"]) for _, g in samples)
        span, gyro_limit = settling_limits(1.)
        confirmation = dict(since_zero_ms=end / MS, native_interior_samples=len(native),
                            yaw_min_deg=min(angles), yaw_max_deg=max(angles), yaw_span_deg=max(angles)-min(angles),
                            max_abs_corrected_gyro_rad_s=max_gyro,
                            eligible=(min(angles) >= 59 and max(angles) <= 61
                                      and max(angles)-min(angles) <= span and max_gyro <= gyro_limit))
    return dict(controller_complete=result["imu_settled"], reason=reason,
                nonzero_targets=len(io.moves), send_count=result["send_count"],
                donor_start_s_since_reference=(donor - trace.ref_board) / NS, stopping_tail_gain=gain,
                additional_drive_ms=(io.stop - trace.cut) / MS,
                zero_decision_deg=relative(io.cut_yaw), release_gyro_rad_s=cutoff_gyro,
                peak_after_zero_deg=peak, controller_endpoint_deg=result["measured_yaw_deg"],
                raw_last_500ms_at_controller_acceptance=confirmation,
                attempted_native_windows_since_zero_ms=[(b - io.stop) / MS for b in io.window_requests],
                terminal_median_deg=statistics.median(tail), terminal_error_deg=statistics.median(tail) - 60)


def held_out(trace):
    # Rolling forecast origins spaced farther apart than the forecast horizon.
    # The target interval and every later observation are inaccessible to its donor search.
    results = {}
    for horizon_ms in (100, 300, 500):
        errors = []
        for sec in range(5, 11):
            at = trace.ref_board + sec * NS
            d = trace.donors(at, 1)[0]
            dt = horizon_ms * MS
            actual = trace.sample(at + dt)[0] - trace.sample(at)[0]
            forecast = trace.sample(d + dt)[0] - trace.sample(d)[0]
            errors.append(math.degrees(forecast - actual))
        results[str(horizon_ms)] = dict(signed_errors_deg=errors,
            median_abs_deg=statistics.median(map(abs, errors)), max_abs_deg=max(map(abs, errors)))
    return results


def build_report(path):
    t = Trace(path)
    donors = t.donors(t.cut, 5)
    old = replay(t, donors[0], 1., False)
    if (old["reason"] != t.observed_reason or old["send_count"] != t.observed["send_count"]
            or abs(old["controller_endpoint_deg"] - t.observed["measured_yaw_deg"]) > 1e-8
            or old["additional_drive_ms"] != 0. or abs(old["terminal_median_deg"] - t.expected_tail) > 1e-8):
        raise ValueError("历史控制器回放与独立原始证据不一致")
    scenarios = [replay(t, d, g, True) for d in donors for g in (1., 0.75, 1.25)]
    stress = [replay(t, donors[0], g, True) for g in (0.25, 2., 3.)]
    # Original recoil may depend on gait phase / stored momentum. Unlike a fixed gain
    # sweep, these gains come directly from the simulated release state of each donor.
    # This is one alternative mechanism, not an identified braking law.
    bias = t.observed["gyro_bias_rad_s"]
    state_gains = [(row["release_gyro_rad_s"] - bias) / (t.imu[t.original_stop][3] - bias)
                   for row in scenarios if row["stopping_tail_gain"] == 1.]
    release_state_sensitivity = [replay(t, d, g, True) for d, g in zip(donors, state_gains)]
    return dict(trial=str(path), run_uuid=t.uuid, observed_stop_gyro_rad_s=t.imu[t.original_stop][3],
                measured_baseline=old, rolling_holdout_in_sustained_drive_ms=held_out(t),
                nominal=scenarios[0], donor_and_stop_tail_scenarios=scenarios,
                additional_stress=stress, release_rate_proportional_tail_sensitivity=release_state_sensitivity,
                evidence="单次同场离线条件预测，标定和制动尾迹取自同一次回零。",
                method="驱动延长按原回零前 300 ms 的航向与角速度匹配五段此前持续驱动，"
                       "选取时不使用回零后目标误差。更晚回零时移植原始制动增量；零后各增量和去偏角速度同步缩放。"
                       "每个试算调用正式控制器。另将制动增量按回零时去偏角速度相对原试次之比缩放，作为替代模型。分叉前复用实录 IMU 和逐帧仲裁，分叉后使用局部模型、理想仲裁。",
                limitations="单次同步采集无法独立验证新制动时的轮地接触相位和尾迹；扰动范围是敏感性假设。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    print(json.dumps(build_report(parser.parse_args().trial.resolve()), indent=2, ensure_ascii=False))
