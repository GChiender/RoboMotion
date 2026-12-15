"""SR12 wheel torque readout diagnostics for four local, historical C turns."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = (Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01')
OUT = BASE/"转向接触与制动复验/轮轴扭矩"
NAMES = ("原地右转60度_001", "原地右转60度_002", "原地左转60度_002", "原地左转60度_003")
AXES = ("FL", "RL", "FR", "RR")
MS = 1_000_000
LAG = 3


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rms(v):
    return float(np.sqrt(np.mean(v*v)))


def profile(t, cmd, kd, s, dq, tau):
    """Shift only the command. Use actual board ages, never a future packet."""
    prev = np.searchsorted(t, s, side="right") - 1
    require(len(prev) > 0 and prev.min() >= 9, "insufficient MIT history")
    rows = []
    for lag in range(10):
        j = prev-lag
        ages = (s-t[j])/MS
        u = kd[j]*(cmd[j]-dq)
        # Descriptive slopes only. Suppress near-rest or rank-deficient fits.
        g = float(u@tau/(u@u)) if rms(u) >= .05 else None
        uc = u-u.mean()
        gc = float(uc@(tau-tau.mean())/(uc@uc)) if rms(uc) >= .05 else None
        rows.append(dict(lag=lag, n=len(j), median_ms=float(np.median(ages)),
                         p05_ms=float(np.percentile(ages, 5)), p95_ms=float(np.percentile(ages, 95)),
                         unit_rmse=rms(tau-u), half_rmse=rms(tau-.5*u), gain=g,
                         centered_gain=gc, predictor_rms=rms(u), tau_rms=rms(tau), dq_rms=rms(dq)))
    return rows


def first_cross(time, value, threshold):
    """Relative integer ns, two consecutive confirmations within the observation window."""
    start = int(np.searchsorted(time, 0))
    if start == 0 or start >= len(time) or value[start-1] >= threshold:
        return None
    hits = (value >= threshold) & (time >= 0) & (time < 14*MS)
    idx = np.flatnonzero(hits[:-1] & hits[1:])
    if len(idx):
        i = idx[0]
        return [max(0, int(time[i-1]))/MS, int(time[i])/MS]
    return None


def timeline(t, host, order):
    require(t.dtype == host.dtype == np.int64 and len(t) == len(host) == len(order) > 1,
            "invalid clocks")
    dt, arrival = np.diff(t), np.diff(host)
    require((dt > 0).all() and dt.max() <= 4*MS and (arrival > 0).all()
            and arrival.max() <= 20*MS and (np.diff(order) > 0).all(), "gap or reordering")
    return dict(n=len(t), board_max_ms=float(dt.max()/MS), board_median_ms=float(np.median(dt)/MS),
                host_max_ms=float(arrival.max()/MS))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load_record(name):
    require(name in NAMES, "only historical SR11 C turns")
    p = BASE/"输入"/name
    source = p.with_suffix(".npz")
    meta = json.loads(p.with_suffix(".json").read_text())
    trial, tail = meta["trial"], meta["tail"]
    require(meta["kind"] == "turn" and meta["session"] == "C"
            and trial["name"] == name and trial["execution_status"] == "aborted"
            and trial["capture_id"] == meta["capture_id"] == "2de55b108fce4a01a1c92836c11f00aa"
            and trial["run_uuid"] == tail["run_uuid"] and trial["device"] == "P30W-C0-HW0D3"
            and trial["boot_id"] == "5ca53af8-f734-4396-93e2-8269f266e0a7"
            and meta["native_sha256"] == sha(source), "unexpected identity, status or bytes")
    with np.load(source, allow_pickle=False) as data:
        return meta, dict(data)


def raw_edge(s, edge, step, dq, tau):
    edges = {"step_rad_s": float(step)}
    w = s-edge
    pre = (w >= -8*MS) & (w < 0)
    require(pre.sum() >= 3 and w[-1] >= 14*MS, "edge clipped")
    for key, value, floor in [("dq", dq, .02), ("tau", tau, .03)]:
        baseline = float(np.median(value[pre]))
        level = float(max(floor, 3*np.ptp(value[pre])))
        edges[key+"_before"] = baseline
        edges[key+"_threshold"] = level
        edges[key+"_ms"] = first_cross(w, (value-baseline)*np.sign(step), level)
    return edges


def plateau_edges(t, cmd, s, dq, tau, start, end):
    # Only constant kd=3 sections. Brackets remain board-time sample intervals.
    changes = np.flatnonzero(np.diff(cmd) != 0)+1
    pairs = []
    for left, i, right in zip(changes, changes[1:], changes[2:]):
        delta = cmd[i]-cmd[i-1]
        if not (start < i < end and abs(delta) >= .2 and t[i]-t[left] >= 8*MS
                and t[right]-t[i] >= 14*MS):
            continue
        a, b = np.searchsorted(s, t[i]+np.array([-8, 14])*MS)
        dt = s[a:b]-t[i]
        v = (tau[a:b]+1.5*(dq[a:b]-cmd[i-1]))/(1.5*delta)
        quality = len(v[dt < 0]) >= 3 and np.max(np.abs(v[dt < 0])) <= .25
        hit = first_cross(dt, v, .5) if quality else None
        pairs.append(dict(mit_index=int(i), board_ns=int(t[i]), delta=float(delta),
                          status=("ok" if hit else "no_cross" if quality else "unstable_baseline"),
                          bracket_ms=hit))
    hits = [row["bracket_ms"] for row in pairs if row["bracket_ms"] is not None]
    return dict(total=len(pairs), resolved=len(hits),
                median_ms=np.median(hits, axis=0).tolist() if hits else None,
                p05_to_p95_ms=[float(np.percentile(np.asarray(hits)[:, 0], 5)),
                               float(np.percentile(np.asarray(hits)[:, 1], 95))] if hits else None,
                edges=pairs)


def quiet(s, z, dq):
    w = s-z
    window = (w >= 0) & (w < 1000*MS)
    vals = np.abs(dq[window])
    tt = w[window]
    bad = np.flatnonzero(vals > .05)
    for i in np.r_[0, bad+1]:
        if i >= len(tt) or tt[i]+200*MS > tt[-1]:
            break
        j = np.searchsorted(tt, tt[i]+200*MS)
        if np.max(vals[i:j+1]) <= .05:
            return dict(start_ms=float(tt[i]/MS), confirmed_ms=float(tt[j]/MS),
                        subsequent_peak=float(np.max(vals[j:])))
    return None


def analyze(name, meta, data):
    s, t = data["send_ns"], data["raw_target_send_ns"]
    trial = meta["trial"]
    result = dict(name=name, status=trial["execution_status"], run_uuid=trial["run_uuid"],
                  source=trial["source_capture_id"], capture_id=meta["capture_id"],
                  native_sha256=meta["native_sha256"], json_sha256=sha(BASE/"输入"/(name+".json")),
                  state=timeline(s, data["mono_ns"], data["state_order"]),
                  mit=timeline(t, data["raw_target_mono_ns"], data["raw_target_order"]))
    require(data["target_fields"].tolist() == "position velocity effort stiffness damping max_effort heart".split()
            and data["joint_names"][3::4].tolist() == [a+"_foot_joint" for a in AXES], "axis or field schema")
    u = data["raw_target"][:, 3::4, :]
    q, dq, tau = (data[f][:, 3::4] for f in ("q", "dq", "tau"))
    require(all(v.shape == (len(s), 4) and np.isfinite(v).all() for v in [q, dq, tau])
            and (data["err_num"][:, 3::4] == 0).all() and (data["state_num"][:, 3::4] == 4096).all(),
            "wheel state invalid")
    require(u.shape == (len(t), 4, 7) and np.isfinite(u).all()
            and (u[:, :, [0, 2, 3]] == 0).all() and (u[:, :, 5] == 60).all()
            and (np.diff(u[:, :, 6], axis=0) % 200 == 1).all()
            and (u[:, :, 6] == u[:, :1, 6]).all(), "bad MIT command or heartbeat")
    vel, kd = u[:, :, 1], u[:, :, 4]
    moving = (vel != 0).any(axis=1)
    ids = np.flatnonzero(moving)
    require(len(ids) and np.all(np.diff(ids) == 1)
            and (kd[moving] == 3).all() and (kd[~moving] == 5).all(), "unexpected wheel modes")
    start, end = int(ids[0]), int(ids[-1]+1)
    require(start >= 20 and end < len(t) and s[-1] >= t[end]+1000*MS
            and t[-1] >= t[end]+1000*MS, "missing margins")
    a, z = int(t[start]), int(t[end])
    echo = meta["tail"]["zero_echo_board_ns"]
    result.update(start_board_ns=a, zero_board_ns=z, start_mit_index=start, zero_mit_index=end,
                  echo_board_ns=echo, echo_to_mit_ms=(z-echo)/MS,
                  walk_kd=float(kd[start, 0]), rest_kd=float(kd[end, 0]),
                  q_range=[float(q.min()), float(q.max())],
                  dq_step=float(np.diff(np.unique(dq)).min()),
                  tau_step=float(np.diff(np.unique(tau)).min()), axes={})
    windows = dict(walk=(a+20*MS, z-20*MS), release=(z, z+10*MS),
                   brake=(z+10*MS, z+250*MS), late=(z+250*MS, z+1000*MS))
    for c, axis in enumerate(AXES):
        v, d, y = vel[:, c], dq[:, c], tau[:, c]
        phases = {}
        for phase, (lo, hi) in windows.items():
            mask = (s >= lo) & (s < hi)
            phases[phase] = profile(t, v, kd[:, c], s[mask], d[mask], y[mask])
        result["axes"][axis] = dict(phases=phases,
            start=raw_edge(s, a, v[start]-v[start-1], d, y),
            zero=raw_edge(s, z, v[end]-v[end-1], d, y),
            quiet=quiet(s, z, d),
            steps=plateau_edges(t, v, s, d, y, start, end))
    return result


def write_json(path, value):
    encoded = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if path.exists():
        require(path.read_text() == encoded, f"existing artifact differs: {path}")
    else:
        with path.open("x") as f:
            f.write(encoded)


def contract():
    # The analysis portion preceding this function is immutable across cases.
    source = Path(__file__).read_bytes().split(b"\ndef contract():")[0]
    return dict(method_sha256=hashlib.sha256(source).hexdigest(),
                plan_sha256=sha(Path(__file__).with_name("actuator_plan.md")),
                calibration=NAMES[0], checks=list(NAMES[1:]), lag_packets=LAG, multiplier=.5,
                right001_sha256="34eab280efec9bb14f716f3c2813b5de27b8cf859a7a2031697a4f2233040fe9",
                independent=False)


def guard(digest):
    p = OUT/"contract.json"
    require(digest == sha(p) and json.loads(p.read_text()) == contract(), "analysis contract changed")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    row = analyze(NAMES[0], *load_record(NAMES[0]))
    require(row["native_sha256"] == contract()["right001_sha256"], "development capture changed")
    write_json(OUT/(NAMES[0]+".json"), row)
    write_json(OUT/"contract.json", contract())
    print(sha(OUT/"contract.json"))


def write_csv(path, rows):
    from io import StringIO
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = stream.getvalue()
    if path.exists():
        require(path.read_text() == text, "existing CSV differs")
    else:
        with path.open("x") as f:
            f.write(text)


def edge_rows(name, result, data):
    s = data["send_ns"]
    t = data["raw_target_send_ns"]
    u = data["raw_target"]
    for edge in ("start", "zero"):
        z = result[edge+"_board_ns"]
        # Long format. Both sensor and held-command timestamps are retained.
        for i in np.flatnonzero((s >= z-20*MS) & (s < z+250*MS)):
            j = int(np.searchsorted(t, s[i], side="right")-1)
            for a, axis in enumerate(AXES):
                k = a*4+3
                yield dict(name=name, axis=axis, edge=edge, state_idx=int(i), state_ns=int(s[i]),
                           relative_ns=int(s[i]-z), dq=data["dq"][i,k], tau=data["tau"][i,k],
                           mit_idx=j, mit_ns=int(t[j]), v=u[j,k,1], kd=u[j,k,4],
                           delayed_mit_ns=int(t[j-LAG]), delayed_v=u[j-LAG,k,1], delayed_kd=u[j-LAG,k,4])


def render_report(results, digest):
    def bracket(z):
        return f"({z[0]:.2f}, {z[1]:.2f}]" if z is not None else "未辨识"

    lines = ["# SR12 轮轴力矩与归零时差", "",
             "仅旧 C 四条中止记录。右001 固定方法，其余三条同场复核。未做独立跨场验证。",
             "比较同刻原倍率与预先固定的滞后 3 个 MIT 包、半倍率假设。两者都用实测本帧 dq。"
             "回读符合公式只能说明遥测信号关系，无法独立验证转矩、传动效率、真实电流、接触力或闭环轨迹。",
             "", "## 行走期间的力矩回读", "",
             "单位为 Nm。前三项误差均为 RMSE。斜率为观测 tau 对滞后 3 包的 kd × (指令速度 − 当前轮速) 的过原点斜率。"
             "最小项在固定半倍率下扫描 0 到 9 包，仅用于诊断。步阶区间为扣除轮速项后的半阶采样区间中位值，单位 ms。", "",
             "|试次|轴|同刻原倍率|同刻半倍率|3 包半倍率|斜率|最小项包数|步阶数|步阶区间|",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    brakes = ["", "## MIT 归零与制动", "",
              "上层零回读至 MIT 全轮零且 kd 从 3 改为 5 的时间、随后原始反馈过线区间和低速确认时间均以 ms 计。"
              "两段误差仍用固定 3 包和半倍率，单位 Nm。低速判定要求连续 200 ms 绝对轮速 ≤ 0.05 rad/s，"
              "末列为从确认到归零后 1 s 的绝对轮速峰值，单位 rad/s。", "",
              "|试次|轴|上层到 MIT|tau 变化|dq 变化|0–10 ms|10–250 ms|低速确认|后续峰值|",
              "|---|---|---:|---|---|---:|---:|---:|---:|"]
    for row in results:
        title = row["name"][2]+row["name"][-3:]
        for axis, a in row["axes"].items():
            parts, steps = a["phases"], a["steps"]
            base, fixed = parts["walk"][0], parts["walk"][LAG]
            best = min(parts["walk"], key=lambda p: p["half_rmse"])
            lines.append(f"|{title}|{axis}|{base['unit_rmse']:.4f}|{base['half_rmse']:.4f}|"
                         f"{fixed['half_rmse']:.4f}|{fixed['gain']:.5f}|{best['lag']}|"
                         f"{steps['resolved']}/{steps['total']}|{bracket(steps['median_ms'])}|")
            q = a["quiet"]
            tail = f"{q['confirmed_ms']:.1f}|{q['subsequent_peak']:.3f}" if q else "未辨识|未辨识"
            brakes.append(f"|{title}|{axis}|{row['echo_to_mit_ms']:.3f}|{bracket(a['zero']['tau_ms'])}|"
                          f"{bracket(a['zero']['dq_ms'])}|{parts['release'][LAG]['half_rmse']:.4f}|"
                          f"{parts['brake'][LAG]['half_rmse']:.4f}|{tail}|")
    return "\n".join(lines+brakes+["", "## 解读限制", "",
        "- 右002 以 2 包残差最小，其他三条以 3 包最小。不同板时发布相位改变包数，不能把 3 包当成已知的固定执行延迟。"
        "采样区间仅对应记录中阈值变化，运动中的边沿可能还受其他轴和接触状态影响。",
        "- 归零最初 10 ms 每轮仅约 5 帧，固定关系有显著瞬态误差。右002 RR 低速确认后再次超过门限。"
        "单轮短时低速不能证明机身停稳。",
        "- dq 与 tau 最小非零读数间隔分别约 0.001984 rad/s、0.001526 Nm。q 集中在 12.5 rad 附近，未作角位移依据。"
        "低激励下斜率不稳定，预测量 RMS 小于 0.05 Nm 的斜率置空，右002 RR 制动段约 0.053 Nm，接近门槛。",
        "- 每条 JSON 保存分段误差、斜率、真实板时差、缺失边沿和低速后峰值。edges.csv 保留起步和归零前 20 至后 250 ms 的原始采样。"
        "profile.csv 保留 4 段逐包扫描。", "",
        "固定方法 SHA-256 为 `"+digest+"`。", ""])


def run(digest):
    guard(digest)
    rows, samples, profiles = [], [], []
    for name in NAMES:
        meta, data = load_record(name)
        result = analyze(name, meta, data)
        write_json(OUT/(name+".json"), result)
        samples.extend(edge_rows(name, result, data))
        rows.append(result)
        for axis, a in result["axes"].items():
            for phase, sweep in a["phases"].items():
                profiles.extend(dict(name=name, axis=axis, phase=phase, **v) for v in sweep)
    write_csv(OUT/"edges.csv", samples)
    write_csv(OUT/"profile.csv", profiles)
    path = OUT/"轮轴回读.md"
    text = render_report(rows, digest)
    if path.exists():
        require(text == path.read_text(), "report differs")
    else:
        with path.open("x") as f:
            f.write(text)
    artifacts = ["contract.json", "edges.csv", "profile.csv", path.name] + [n+".json" for n in NAMES]
    write_json(OUT/"index.json", {p:sha(OUT/p) for p in artifacts})
    print(OUT, "profiles", len(profiles), "samples", len(samples))


def verify(digest):
    """Independent readback via scalar bisect and direct raw-array arithmetic."""
    from bisect import bisect_right
    guard(digest)
    for path, expected in json.loads((OUT/"index.json").read_text()).items():
        require(sha(OUT/path) == expected, f"corrupt artifact {path}")
    with (OUT/"profile.csv").open() as f:
        csv_rows = {(r["name"], r["axis"], r["phase"], int(r["lag"])):r for r in csv.DictReader(f)}
    with (OUT/"edges.csv").open() as f:
        raw = list(csv.DictReader(f))
    checked, samples, total, resolved = 0, 0, 0, 0
    for name in NAMES:
        p = BASE/"输入"/name
        result = json.loads((OUT/(name+".json")).read_text())
        meta = json.loads(p.with_suffix(".json").read_text())
        require(sha(p.with_suffix(".npz")) == result["native_sha256"] == meta["native_sha256"]
                and sha(p.with_suffix(".json")) == result["json_sha256"], "changed source")
        with np.load(p.with_suffix(".npz"), allow_pickle=False) as reader:
            data = dict(reader)
        s, t, u = data["send_ns"], data["raw_target_send_ns"].tolist(), data["raw_target"]
        switches = np.flatnonzero(np.diff(u[:, 3, 4]))+1
        require(len(switches) == 2, "expected two mode transitions")
        a, z = [t[i] for i in switches]
        require((a, z) == (result["start_board_ns"], result["zero_board_ns"])
                and (z-meta["tail"]["zero_echo_board_ns"])/MS == result["echo_to_mit_ms"],
                "MIT bounds or echo mismatch")
        phases = {"walk":(a+20*MS, z-20*MS), "release":(z, z+10*MS),
                  "brake":(z+10*MS, z+250*MS), "late":(z+250*MS, z+1000*MS)}
        prev = np.array([bisect_right(t, int(ns))-1 for ns in s])
        for axis, wheel in zip(AXES, [3, 7, 11, 15]):
            x = result["axes"][axis]
            edges = x["steps"]["edges"]
            n = sum(r["status"] == "ok" for r in edges)
            require((n, len(edges)) == (x["steps"]["resolved"], x["steps"]["total"]), "step count")
            total += len(edges)
            resolved += n
            for phase, (lo, hi) in phases.items():
                ix = np.flatnonzero((s >= lo) & (s < hi))
                y, dq = data["tau"][ix, wheel], data["dq"][ix, wheel]
                for lag in range(10):
                    r = x["phases"][phase][lag]
                    c = csv_rows[(name, axis, phase, lag)]
                    packets = prev[ix]-lag
                    velocity, kd = u[packets, wheel, 1], u[packets, wheel, 4]
                    prediction = kd*velocity-kd*dq
                    age = (s[ix]-np.array(t)[packets])/MS
                    require(len(y) == r["n"] == int(c["n"]) and (age >= 0).all(), "bad count or causality")
                    tests = dict(unit_rmse=np.linalg.norm(y-prediction)/np.sqrt(len(y)),
                                 half_rmse=np.linalg.norm(2*y-prediction)/(2*np.sqrt(len(y))),
                                 median_ms=np.median(age))
                    if np.linalg.norm(prediction) >= .05*np.sqrt(len(y)):
                        tests["gain"] = np.linalg.lstsq(prediction[:, None], y, rcond=None)[0][0]
                    else:
                        require(r["gain"] is None and c["gain"] == "", "weak excitation")
                    for field, value in tests.items():
                        require(abs(value-r[field]) < 1e-10 and abs(value-float(c[field])) < 1e-10,
                                "profile mismatch "+field)
                    checked += 1
        for r in raw:
            if r["name"] != name:
                continue
            i = int(r["state_idx"])
            w = 3+4*AXES.index(r["axis"])
            j = prev[i]
            edge = a if r["edge"] == "start" else z
            require(s[i] == int(r["state_ns"]) == int(r["relative_ns"])+edge
                    and t[j] == int(r["mit_ns"]) and t[j-3] == int(r["delayed_mit_ns"])
                    and j == int(r["mit_idx"]) and float(r["dq"]) == data["dq"][i, w]
                    and float(r["tau"]) == data["tau"][i, w]
                    and float(r["v"]) == u[j, w, 1] and float(r["kd"]) == u[j, w, 4]
                    and float(r["delayed_v"]) == u[j-3, w, 1] and float(r["delayed_kd"]) == u[j-3, w, 4],
                    "raw sample mismatch")
            samples += 1
    require(checked == len(csv_rows) == 640 and samples == len(raw) == 4320, "coverage mismatch")
    summary = dict(contract_sha256=digest, index_sha256=sha(OUT/"index.json"), profiles=checked,
                   edge_samples=samples, steps=total, resolved=resolved,
                   independent_validation=False, offline_readback=True)
    write_json(OUT/"readback.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("digest", nargs="?")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.digest)
    else:
        verify(args.digest)
