"""Offline production-controller replay of the sealed −60°/0.18 rad/s trials."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from replay_settled_turn import DONOR_HORIZON, MS, NS, PERIOD_NS, ReplayClock
from replay_two_turns import load_trace, relative, run_controller


class FieldClock(ReplayClock):
    """Use original host stamps for the original run, measured per-tick costs on an alternative schedule."""

    def __init__(self, trace, journal, historical):
        super().__init__(trace.start)
        self.historical = historical
        self.first = {}
        self.attempt = {}
        self.sent = {}
        for row in journal:
            stamp = row["host_mono_ns"]
            tick = round((stamp - self.start) / PERIOD_NS)
            self.first.setdefault(tick, stamp)
            if row["event"] == "send_attempt":
                self.attempt[row["seq"]] = stamp
            if row["event"] == "sent":
                self.sent[row["seq"]] = stamp
        self.tick_costs = {}
        for seq, attempt in self.attempt.items():
            tick = round((attempt - self.start) / PERIOD_NS)
            first = self.first[tick]
            period_offset = first - (self.start + tick * PERIOD_NS)
            if 0 <= period_offset <= 10 * MS:
                self.tick_costs[tick] = (period_offset, self.sent[seq] - first)
        self.typical = tuple(round(statistics.median(a)) for a in zip(*self.tick_costs.values()))
        self.last_health = None
        self.send_cost = 0
        self.check_events = []

    def health(self):
        if self.historical:
            self.now = max(self.now, self.first.get(self.tick, self.now))
        else:
            delay, self.send_cost = self.tick_costs.get(self.tick, self.typical)
            self.now += delay
            self.last_health = self.now

    def event(self, row):
        if row["event"] == "sent" or self.historical and row["event"] in ("turn_imu", "arbiter_sample"):
            self.check_events.append(row)
        if row["event"] != "send_attempt":
            return
        if self.historical:
            # The archive resolves the SDK attempt and subsequent 'sent' journal stamp.
            # Advance through the synchronous dispatch before returning to execute_turn.
            self.now = max(self.now, self.sent[row["seq"]])
        elif self.now == self.last_health:
            self.now += self.send_cost


def sustained_holdout(t):
    rows = []
    for at in range(t.ref_board + 4*NS, t.cut - 500*MS, NS):
        d = t.donors(at, 1)[0]
        errors = {}
        for dt in (100, 250, 500):
            future = dt * MS
            actual = math.remainder(t.sample(at+future)[0] - t.sample(at)[0], math.tau)
            predicted = math.remainder(t.sample(d+future)[0] - t.sample(d)[0], math.tau)
            errors[str(dt)] = math.degrees(math.remainder(predicted - actual, math.tau))
        rows.append(dict(forecast_board_ns=at, donor_board_ns=d, signed_delta_error_deg=errors))
    return rows


def compact_case(row):
    for k in ("min", "max"):
        row[f"{k}_nonzero_send_gap_ms"] = row.pop(f"{k}_positive_send_gap_ms")
    row["zero_after_last_nonzero_send_ms"] = row.pop("zero_after_last_positive_send_ms")
    return row


def historic_events(replayed, field):
    """Compare observation payloads and clocks independently of command/endpoint equality."""
    fields = {
        "sent": ("seq", "stage", "x", "y", "yaw", "host_mono_ns"),
        "turn_imu": ("stage", "receive_mono_ns", "board_ns", "yaw_rad", "gyro_z_rad_s"),
        "arbiter_sample": ("stage", "receive_mono_ns", "x", "y", "yaw"),
    }
    counts = {}
    for name, keys in fields.items():
        def values(rows):
            return [tuple(r[k] for k in keys) for r in rows if r["event"] == name]
        actual = values(field)
        if values(replayed) != actual:
            raise ValueError(f"历史回放与原始 {name} 不符")
        counts[name] = len(actual)
    return counts


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spans(rows):
    return dict(cases=len(rows), accepted_by_controller=sum(r["controller_complete"] for r in rows),
                final_inside_1deg=sum(abs(r["final_error_deg"]) <= 1 for r in rows),
                final_median_range_deg=[min(r["final_median_deg"] for r in rows),
                                        max(r["final_median_deg"] for r in rows)],
                final_error_range_deg=[min(r["final_error_deg"] for r in rows),
                                       max(r["final_error_deg"] for r in rows)],
                release_range_deg=[min(r["release_deg"] for r in rows),max(r["release_deg"] for r in rows)],
                reasons={s:sum(r["reason"] == s for r in rows) for s in sorted({r["reason"] for r in rows if r["reason"]})})


def build(session):
    trials = []
    observed = {}
    journals = {}
    donors = {}
    field = []
    for number in ("001", "002"):
        path = session/"自动补录"/f"原地右转60度_{number}"
        t, summary = load_trace(path, target=-60)
        t.imu_angle_at_cut = relative(t.imu[t.original_stop][2], t.ref_yaw)
        t.recorded_zero_ns = summary["sdk_zero_host_ns"]
        trials.append(t)
        observed[t.path.name] = summary
        journals[t] = [json.loads(s) for s in (path/"commands.jsonl").read_text().splitlines()]
        donors[t] = t.donors(t.cut, 5)
        d = t.expected_tail - t.imu_angle_at_cut
        field.append(dict(trial=t.path.name, run_uuid=t.uuid, ref_board_ns=t.ref_board, release_board_ns=t.cut,
                          release_sdk_sent_mono_ns=t.recorded_zero_ns, release_deg=t.imu_angle_at_cut,
                          settled_deg=t.expected_tail, signed_recoil_deg=d,
                          release_bias_corrected_gyro_rad_s=t.imu[t.original_stop][3]-t.observed["gyro_bias_rad_s"],
                          native_imu_samples=len(t.ts), native_max_gap_ms=max(b-a for a,b in zip(t.ts,t.ts[1:]))/MS,
                          field_nonzero_sends=sum(bool(v) for v in t.sent.values()),
                          donor_origin_board_ns=donors[t], donor_horizon_ms=DONOR_HORIZON/MS))
        files = [path/"trial.json", path/"commands.jsonl", path/"data/raw.jsonl.gz",
                 *(session / name for name in summary["source_files"])]
        field[-1]["sha256_by_session_relative_path"] = {str(f.relative_to(session)):sha256(f) for f in files}
    losses = [row["signed_recoil_deg"] for row in field]
    window = 59 + max(losses), 61 + min(losses)

    def run(t, d, brake, *, historic=False, points=False, **kw):
        clock = FieldClock(t, journals[t], historic)
        result = run_controller(t, d, brake, False if historic else "settled_angle_v2",
                                timing=clock, window=window, points=points, **kw)
        if historic:
            result["exact_field_events"] = historic_events(clock.check_events, journals[t])
        sent = [r for r in clock.check_events if r["event"] == "sent"]
        first_move = next(i for i,r in enumerate(sent) if r["yaw"])
        first_zero = next(i for i,r in enumerate(sent) if i > first_move and r["yaw"] == 0)
        if any(r["yaw"] for r in sent[first_zero:]):
            raise ValueError("回零后出现非零下发")
        result["abort_zeros"] = sum(r["stage"] == "abort" and r["yaw"] == 0 for r in sent)
        result["subsequent_nonzero_sends"] = 0
        return compact_case(result)

    actual = [run(t, donors[t][0], t, historic=True, points=True) for t in trials]
    nominal, timing, scaled, amplitude, dropout = [], [], [], [], []
    for t in trials:
        for i, d in enumerate(donors[t]):
            for brake in trials:
                case = run(t, d, brake, points=i == 0)
                nominal.append(case)
                origin_rate = brake.imu[brake.original_stop][3] - brake.observed["gyro_bias_rad_s"]
                scaled.append(run(t, d, brake, braking_gain=case["release_corrected_gyro_rad_s"]/origin_rate))
                for delay in (2, 4, 6, 8):
                    timing.append(run(t, d, brake, arrival_delay_ms=delay))
                if i == 0:
                    for gain in (.5, 1.5, 2., 3.):
                        amplitude.append(run(t, d, brake, braking_gain=gain))
        dropout.append(run(t, donors[t][0], t, drop_on_entry=True))

    groups = dict(nominal=nominal, arrival_delay_sensitivity=timing, rate_proportional_tail=scaled,
                  tail_gain_stress=amplitude, near_window_imu_dropout=dropout)
    return dict(
        schema_version=1, target_deg=-60, requested_yaw_rate_rad_s=-.18, session=str(session),
        empirical_right_recoil_deg=losses, derived_release_magnitude_window_deg=list(window),
        field=field, field_tail_measurement=observed, historical=actual,
        drive_segment_holdout={t.path.name:sustained_holdout(t) for t in trials},
        summary={k:spans(rows) for k,rows in groups.items()},
        nominal_by_drive_and_tail={f"{t.path.name}/{b.path.name}":spans(
            [r for r in nominal if r["drive_trial"]==t.path.name and r["braking_trial"]==b.path.name])
            for t in trials for b in trials}, **groups,
        mechanics=[
            "历史回放逐周期重用实际控制器IMU元组、仲裁队列及主机处理时刻，并校验全部 SDK 命令顺序、回零角、终止原因与独立尾窗。",
            "新策略采用同一正式 execute_turn。命令周期检查看到按原周期实测的处理耗时；细分轮询无对应历史检查，采用理想10ms轮询，并用正向2/4/6/8ms附加接收延时改变观测相位。",
            "每次从本场全速驱动段按分叉前300ms的航向增量、角速度匹配五个相隔至少一秒的候选。各候选的一秒未来完全早于原回零，预测每点使用对应实测增量和角速度。",
            "重放原生板时和独立订阅主机到达时刻，在原决策IMU处校准时差。分叉后仲裁假定指令正常跟随，沿用实测回调节奏，归档仲裁结束后用30ms周期。未模拟摄像头、实时文件I/O故障或真实步态控制器。",
            "制动从虚拟回零决策样本起移植被选试次的整段原生制动尾迹；源回零至执行的延迟包含在尾迹中。峰值与尾窗来自完整原生流。误差为停稳角减去−60°。速率比例缩放与增益扫描仅是敏感性假设。",
            "两个尾迹同时用于选窗及回放。跨试次尾迹交换和同场驱动片段留出均不构成独立实机验收；真实新回零的轮地接触、反冲和主机负载仍未知。",
            "人为断流用例只验证控制器失鲜后发出的中止零速；该组停稳预测锚在最后可见样本，不能据此断言断流期间的物理转角。"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.session.resolve()), ensure_ascii=False, indent=2, allow_nan=False))
