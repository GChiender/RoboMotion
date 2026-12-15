"""Production-controller replay of 002/003, with explicit open-loop empirical plant branches."""

import argparse
import bisect
import json
import math
from pathlib import Path
import statistics

from replay_settled_turn import (DONOR_HORIZON, MS, NS, PERIOD_NS, ReplayClock, ReplayTransport,
                                Trace, execute_turn)
from auto_turn_tail import measure_settled_tail

LOW = 60.89076921553244
HIGH = 61.878429763358334
CENTER = (LOW + HIGH) / 2


def relative(yaw, reference):
    return math.degrees(math.remainder(yaw - reference, math.tau))


def host_at(trace, board):
    """Board-to-receiver clock for an anchor between recorded samples (using elapsed ns)."""
    i = bisect.bisect_right(trace.ts, board) - 1
    return trace.hosts[i] + (board - trace.ts[i])


class BranchPlant(ReplayTransport):
    def __init__(self, trace, clock, donor, brake, delay_ms, gain, drop_on_entry, *, low=LOW):
        super().__init__(trace, clock, donor, gain)
        self.brake = brake
        self.delay = delay_ms * MS
        self.drop_on_entry = drop_on_entry
        self.direction = math.copysign(1., trace.observed["target_yaw_deg"])
        self.low = low
        self.dropped = False
        self.watch = False
        self.stop_host = self.stop_request_host = None
        self.point_sources = {}
        self.command_history = []
        self.arbitration_fork = None
        self.echo_rows = sorted({row for rows in trace.echo.values() for row in rows})
        self.echo_times = [row[0] for row in self.echo_rows]
        self.last_echo = None
        self.donor_host = host_at(trace, donor)
        self.original_cut_host = trace.imu[trace.original_stop][0]
        self.rx_delta = self.original_cut_host - host_at(trace, trace.cut)
        self.tail_host = host_at(brake, brake.cut)

    def braking(self, dt):
        source = self.brake
        yaw, gyro = source.sample(source.cut + dt)
        delta = math.remainder(yaw - source.sample(source.cut)[0], math.tau)
        return (self.cut_yaw + self.gain * delta,
                self.trace.observed["gyro_bias_rad_s"]
                + self.gain * (gyro - source.observed["gyro_bias_rad_s"]))

    def latest_imu(self):
        t, now = self.trace, self.clock.now
        if self.moves:
            self.watch = True
        if not self.watch:
            out = super().latest_imu()
            if out:
                self.point_sources[out[1]] = "observed_sdk_tick"
            return out
        # Before forking, play the recorded native receive clock (align its independent
        # subscriber once at the field decision). A positive delay perturbs availability,
        # never makes a future sample visible to the controller.
        if self.stop is not None:
            source = self.brake
            host_shift = self.stop_host - self.tail_host
            board_shift = self.stop - source.cut
            label = "counterfactual_braking"
        elif now - self.delay > self.original_cut_host:
            source = t
            host_shift = self.original_cut_host + self.delay - self.donor_host
            board_shift = t.cut - self.donor
            label = "counterfactual_continued_drive"
        else:
            source = t
            host_shift = self.rx_delta + self.delay
            board_shift = 0
            label = "observed_raw_prebranch"
        i = bisect.bisect_right(source.hosts, now - host_shift) - 1
        if i < 0:
            return None
        board = source.ts[i] + board_shift
        if self.last_sample is not None and board <= self.last_sample[1]:
            return self.last_sample
        if self.stop is not None:
            yaw, gyro = self.braking(board - self.stop)
        elif label == "counterfactual_continued_drive":
            yaw, gyro = self.moving(board)
        else:
            yaw, gyro = source.yaws[i], source.gyros[i]
        if self.drop_on_entry and self.stop is None and self.direction * relative(yaw, t.ref_yaw) >= self.low:
            self.dropped = True
        if self.dropped and self.stop is None:
            return self.last_sample
        self.last_sample = source.hosts[i] + host_shift, board, yaw, gyro
        self.point_sources[board] = label
        return self.last_sample

    def turn_imu_window(self, end_board_ns):
        if self.stop is None or end_board_ns - self.stop < 500 * MS:
            return ()
        source = self.brake
        delta = self.stop - source.cut
        lo = bisect.bisect_right(source.ts, end_board_ns - delta - 500 * MS) - 1
        hi = bisect.bisect_right(source.ts, end_board_ns - delta)
        rows = []
        for i in range(lo, hi):
            b = source.ts[i] + delta
            yaw, gyro = self.braking(b - self.stop)
            rows.append((source.hosts[i] + self.stop_host - self.tail_host, b, yaw, gyro))
        if not rows or rows[-1] != self.last_sample:
            raise ValueError("制动全频窗与正常控制入口最新样本不一致")
        self.window_requests.append(end_board_ns)
        return tuple(rows)

    def send(self, x, y, yaw):
        if x or y or yaw not in (0., .18 * self.direction) or (yaw and self.stop is not None):
            raise ValueError("只有一次指定方向恒速驱动及后续持续回零可用于该回放")
        now = self.clock.now
        if yaw:
            self.moves.append(now)
        elif self.moves and self.stop is None:
            self.stop_host, self.stop, self.cut_yaw = self.last_sample[:3]
            self.stop_request_host = now
            self.arbitration_fork = now
        self.command_history.append((now, yaw))
        self.last = yaw

    def turn_arbiter_samples(self):
        now = self.clock.now
        # The historical zero cannot arbitrate an alternative request. Switch the
        # setpoint value after either release diverges, preserving measured echo cadence.
        if self.watch and self.last and now > self.original_cut_host and self.arbitration_fork is None:
            self.arbitration_fork = self.original_cut_host
        previous = self.last_echo[0] if self.last_echo else 0
        i = bisect.bisect_right(self.echo_times, previous)
        end = bisect.bisect_right(self.echo_times, now)
        times = list(self.echo_times[i:end])
        first_extra = max(previous, self.echo_times[-1]) + 30 * MS
        if first_extra <= now:
            times.extend(range(first_extra, now+1, 30*MS))
        rows = []
        for stamp in times:
            if self.arbitration_fork is None or stamp <= self.arbitration_fork:
                row = self.echo_rows[bisect.bisect_left(self.echo_times, stamp)]
            else:
                j = bisect.bisect_left(self.command_history, (stamp,)) - 1
                row = (stamp, 0., 0., self.command_history[j][1] if j >= 0 else 0.)
            rows.append(row)
            self.last_echo = row
        return rows, self.last_echo


def load_trace(path, target=60):
    meta = json.loads((path / "trial.json").read_text())
    tail = measure_settled_tail(path, meta, target)
    t = Trace(path, tail_summary=tail)
    if any(b < a for a, b in zip(t.hosts, t.hosts[1:])):
        raise ValueError("所选场次 IMU 接收时序不适合回放")
    return t, tail


def run_controller(t, donor, tail, profile, *, arrival_delay_ms=0, braking_gain=1., drop_on_entry=False,
                   points=True, timing=None, window=(LOW, HIGH)):
    clock = timing if timing is not None else ReplayClock(t.start + 2*MS)
    target = t.observed["target_yaw_deg"]
    sign = math.copysign(1., target)
    low, high = window
    branch = profile == "settled_angle_v2"
    plant = (BranchPlant(t, clock, donor, tail, arrival_delay_ms, braking_gain, drop_on_entry, low=low) if branch
             else ReplayTransport(t, clock, donor, 1.))
    log = []
    def journal(row):
        log.append(row)
        if timing is not None:
            timing.event(row)
    try:
        result = execute_turn(t.observed["action"], plant, timing.health if timing is not None else lambda: None,
                              journal, clock=clock,
                              turn_rate=.18, settled_angle=profile)
        reason = None
    except RuntimeError as exc:
        reason = str(exc)
        result = next(e for e in reversed(log) if e["event"] == "turn_incomplete")
    moves = [e for e in log if e["event"] == "sent" and e["yaw"] != 0]
    zero = next(e for e in log if e["event"] == "sent" and moves and e["seq"] > moves[-1]["seq"])
    first_zero = zero["host_mono_ns"]
    cut = relative(plant.cut_yaw, t.ref_yaw)
    anchor = tail.cut
    terminal = [relative(plant.braking(b-anchor)[0], t.ref_yaw) for b in tail.ts
                if tail.tail_window[0] <= b <= tail.tail_window[-1]]
    peak = (max if sign > 0 else min)(relative(plant.braking(b-anchor)[0], t.ref_yaw) for b in tail.ts if b >= anchor)
    last = statistics.median(terminal)
    if branch:
        evidence = "counterfactual_braking"
        cut_source = plant.point_sources[plant.stop]
    else:
        evidence = cut_source = "measured"
    sdk_imu = next(e for e in log if e["event"]=="turn_imu" and e["board_ns"] == plant.stop)
    release = next((e for e in log if e["event"]=="turn_release"), {})
    record = dict(profile=profile or "standard", drive_trial=t.path.name, braking_trial=tail.path.name,
                  donor_s=(donor-t.ref_board)/NS if branch and plant.stop > t.cut else None,
                  added_arrival_delay_ms=arrival_delay_ms, assumed_braking_gain=braking_gain,
                  release_board_delta_from_recorded_ms=(plant.stop-t.cut)/MS,
                  zero_send_delta_from_recorded_tick_ms=(first_zero - clock.start)/MS - t.original_stop*100,
                  zero_virtual_host_minus_field_sdk_sent_ms=(first_zero-t.recorded_zero_ns)/MS,
                  zero_after_last_positive_send_ms=(first_zero-moves[-1]["host_mono_ns"])/MS,
                  min_positive_send_gap_ms=min((b["host_mono_ns"]-a["host_mono_ns"])/MS for a,b in zip(moves,moves[1:])),
                  max_positive_send_gap_ms=max((b["host_mono_ns"]-a["host_mono_ns"])/MS for a,b in zip(moves,moves[1:])),
                  nonzero_sends=len(moves), send_count=result["send_count"],
                  release_deg=cut, release_source=cut_source,
                  dropped_imu_from_lower_window=drop_on_entry, release_tick_type=release.get("release_decision_tick"),
                  release_corrected_gyro_rad_s=sdk_imu["gyro_z_rad_s"]-result["gyro_bias_rad_s"],
                  margin_to_common_window_deg=min(sign*cut-low,high-sign*cut),
                  peak_deg=peak, peak_and_tail_source=evidence, final_median_deg=last, final_error_deg=last-target,
                  controller_complete=result["imu_settled"], reason=reason, controller_endpoint_deg=result["measured_yaw_deg"],
                  raw_window_checks_since_zero_ms=[(b-plant.stop)/MS for b in plant.window_requests],
                  raw_window_samples=result.get("settling_raw_samples"), raw_window_max_gyro=result.get("settling_peak_abs_gyro_rad_s"),
                  raw_window_span_deg=result.get("settling_yaw_span_deg"))
    # This maps every native point in the authoritative tail window as well as the
    # 10/100 Hz controller observations; a whole transplanted segment is counterfactual.
    record["native_segments"] = [dict(provenance="observed", source_trial=t.path.name,
                                      first_board_ns=t.ref_board, last_board_ns=min(t.cut,plant.stop))]
    if branch and plant.stop > t.cut:
        record["native_segments"].append(dict(provenance="counterfactual_continued_drive", source_trial=t.path.name,
                                               original_board_origin_ns=donor, virtual_board_origin_ns=t.cut,
                                               virtual_end_board_ns=plant.stop))
    record["native_segments"].append(dict(provenance=evidence, source_trial=tail.path.name,
                                         original_board_origin_ns=tail.cut, virtual_board_origin_ns=plant.stop,
                                         virtual_end_board_ns=plant.stop+(tail.tail_window[-1]-tail.cut),
                                         braking_gain=braking_gain))
    if not branch:
        actual = [json.loads(l) for l in (t.path/'commands.jsonl').read_text().splitlines()]
        fields = ("seq","phase","x","y","yaw")
        def sent(es): return [tuple(e[k] for k in fields) for e in es if e['event']=='sent']
        if (sent(log)!=sent(actual) or reason!=t.observed_reason or abs(cut-t.imu_angle_at_cut)>1e-8
                or abs(result["measured_yaw_deg"]-t.observed["measured_yaw_deg"])>1e-8
                or abs(last-t.expected_tail)>1e-8):
            raise ValueError("原策略下发序列、终止或独立尾窗复现失败")
        record["exact_historical_command_sequence"] = True
    if points:
        record["recorded_prefix_through_board_ns"] = min(t.cut,plant.stop)
        series = []
        for e in log:
            if e["event"] != "turn_imu" or e["board_ns"]<min(t.cut,plant.stop): continue
            label = plant.point_sources[e["board_ns"]] if branch else "measured"
            series.append([e["board_ns"]-t.ref_board, e["measured_yaw_deg"], label])
        record["control_points_from_divergence"] = series
    return record


def compare_10hz(t, donors):
    result = []
    for d in donors:
        io = ReplayTransport(t,None,d,1.)
        samples = []
        for tick in range(t.original_stop-4,t.original_stop+8):
            if tick<=t.original_stop:
                _,b,y,g=t.imu[tick]
                source="observed_sdk_tick"
            else:
                tt=d+(tick-t.original_stop)*PERIOD_NS
                i=bisect.bisect_right(t.ts,tt)-1
                b=t.ts[i]+t.cut-d; y,g=io.moving(b)
                source="counterfactual_continued_drive"
            a=relative(y,t.ref_yaw)
            f=math.degrees(max(0.,min(.234,g-t.observed["gyro_bias_rad_s"])))
            samples.append((tick-t.original_stop,a,f,source))
        picks={}
        for name,condition in [("first_entry",lambda a,f:a>=LOW),
                               ("projected_half_tick",lambda a,f:a>=LOW and (a+f*.05>=CENTER or a>=HIGH)),
                               ("fixed_center",lambda a,f:a>=CENTER)]:
            k,a,f,s=next(row for row in samples if condition(row[1],row[2]))
            picks[name]=dict(ticks_after_historical_stop=k,release_deg=a,margin_deg=min(a-LOW,HIGH-a),source=s)
        result.append(dict(donor_s=(d-t.ref_board)/NS,rules=picks))
    return result


def build(session):
    ts={}; obs={}
    for k in ("002","003"):
        t,summary=load_trace(session/'自动补录'/f'原地左转60度_{k}')
        t.recorded_zero_ns=summary["sdk_zero_host_ns"]
        t.imu_angle_at_cut=relative(t.imu[t.original_stop][2],t.ref_yaw)
        ts[k]=t;obs[k]=summary
    donors={k:t.donors(t.cut,5 if k=="002" else 1) for k,t in ts.items()}
    history=[run_controller(ts[k],donors[k][0],ts[k],p) for k,p in (("002",False),("003","settled_angle_v1"))]
    normal=[]; sensitivity=[]; stress=[]; scaled=[]
    for k,t in ts.items():
        for d in donors[k]:
            for b in ts.values():
                case = run_controller(t,d,b,"settled_angle_v2")
                normal.append(case)
                # Alternative momentum-dependent braking law. Both gain inputs precede
                # their respective zero and no held-out target errors enter the ratio.
                source_gyro = b.imu[b.original_stop][3] - b.observed["gyro_bias_rad_s"]
                gain = case["release_corrected_gyro_rad_s"] / source_gyro
                scaled.append(run_controller(t,d,b,"settled_angle_v2",braking_gain=gain))
                for delay in (2,4,6,8):
                    sensitivity.append(run_controller(t,d,b,"settled_angle_v2",arrival_delay_ms=delay))
    for b in ts.values():
        for gain in (.5,1.5,2.,3.):
            stress.append(run_controller(ts["003"],donors["003"][0],b,"settled_angle_v2",braking_gain=gain))
    dropout=run_controller(ts["003"],donors["003"][0],ts["003"],"settled_angle_v2",drop_on_entry=True)
    return dict(source_trials=obs,historical=history,ten_hz_rules={k:compare_10hz(t,donors[k]) for k,t in ts.items()},
                nominal=normal, positive_arrival_delay_sensitivity=sensitivity,braking_amplitude_stress=stress,
                release_rate_proportional_tail_sensitivity=scaled, near_window_imu_dropout=dropout,
                raw_source_annotation="每段 native_segments 为每个原始 IMU 采样点给出来源与时间映射。"
                       "虚拟板时=原始板时−original_board_origin_ns+virtual_board_origin_ns；"
                       "重构航向增量=原尾迹各点相对源回零的实测增量×braking_gain。",
                schema="control_points_from_divergence 各行 [相对本场静止基准的板时差ns,相对航向deg,来源]。"
                       "原始尾迹每个时刻平移到新回零板时；所有改写回零时序后的角度和陀螺仪均为反事实。"
                       "峰值和尾窗扫描完整200Hz记录，尾窗取所移植原尾迹固定停稳窗口。"
                       "近端用原始独立订阅接收时刻，在原决策样本处校准其与控制回调的单次时差。"
                       "仲裁分叉后复用实录回调节奏、模拟指令跟随。附加0..8ms接收延迟测试观测与轮询相位。"
                       "两次尾迹已用于选择公共窗口，不能构成独立现场验证。")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    print(json.dumps(build(p.parse_args().session.resolve()),ensure_ascii=False,indent=2))
