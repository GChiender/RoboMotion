#!/usr/bin/python3
"""Audit full-axis synthetic joint pulses from original offline SDK wire payloads."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "Tools/p30w_motion"))
from prepare import NAMES, STATE, TARGET, TOPICS, TYPES, plain, values

MS = 1_000_000
SAMPLING_MS = {"target": 2, "state": 2, "imu": 4, "cmd": 20}
SESSIONS = ("synthetic_train", "synthetic_holdout")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(row, condition, explanation):
    if not condition:
        row["failures"].append(explanation)


def read_raw(path):
    clocks = defaultdict(list)
    streams = defaultdict(list)
    first = last = None
    with gzip.open(path, "rb") as src:
        for line_no, line in enumerate(src, 1):
            try:
                wall, mono, topic, payload = json.loads(line)
                stream = TOPICS[topic]
                buf = io.BytesIO(bytes.fromhex(payload))
                msg = TYPES[topic].decode(buf)
                require(not buf.read(1) and msg.schema_version == msg.SCHEMA_VERSION, "bad wire envelope")
                board = msg.send_time_ns
                require(type(wall) is int and type(mono) is int and min(board, wall, mono) > 0, "bad clock")
                if last:
                    require(mono >= last[1] and wall >= last[2], "decreasing host receive clock")
                if first is None:
                    first = (board, mono, wall)
                last = (board, mono, wall)
                if stream == "imu":
                    for member in (msg.acceleration, msg.angular_velocity, msg.quaternion):
                        require(member.send_time_ns == board and member.schema_version == member.SCHEMA_VERSION,
                                "IMU child clock/schema mismatch")
                clocks[stream].append(last)
                streams[stream].append(values(stream, plain(msg)))
            except Exception as exc:
                raise ValueError(f"row {line_no}: {exc}") from exc
    require(set(streams) == set(SAMPLING_MS), "incomplete stream inventory")
    return ({k: np.asarray(v, dtype=np.int64) for k, v in clocks.items()},
            {k: np.asarray(v, dtype=float) for k, v in streams.items()})


def trace_hash(matrix):
    return sha(np.ascontiguousarray(matrix, dtype="<f8").tobytes())


def inspect_episode(ep, path, declared, axes):
    clocks, streams = read_raw(path)
    ep["raw_sha256"] = sha(path.read_bytes())
    ep["rows"] = {k: len(v) for k, v in clocks.items()}
    all_clocks = np.concatenate(list(clocks.values()))
    ep["clock_bounds_ns"] = {
        k: [int(min(col)), int(max(col))]
        for k, col in zip(("board", "host_mono", "host_unix"), all_clocks.T)
    }
    for stream, clock in clocks.items():
        check(ep, np.all(np.diff(clock[:, 0]) == SAMPLING_MS[stream] * MS),
              f"{stream} does not have the declared continuous sample grid")
        require(np.isfinite(streams[stream]).all(), f"non-finite {stream} payload")
    ts = clocks["state"][:, 0]
    cmd_clock = clocks["target"]
    require(np.array_equal(ts, cmd_clock[:, 0]), "target and feedback grids differ")
    check(ep, np.all(cmd_clock[:, 1] <= clocks["state"][:, 1]), "target received after coincident state")
    state = streams["state"]
    target = streams["target"]
    q, dq, tau = (state[:, :, STATE.index(key)] for key in ("position", "velocity", "effort"))
    ref, dref, ff, kp, kd, cap = (
        target[:, :, TARGET.index(key)] for key in ("position", "velocity", "effort", "stiffness", "damping", "max_effort")
    )
    ep["state_q_dq_tau_sha256"] = trace_hash(state[:, :, :3])
    ep["imu_values_sha256"] = trace_hash(streams["imu"])
    ep["initial_reference_q_sha256"] = trace_hash(ref[0])
    check(ep, np.all(ff[0] == 0) and np.all(ff[-1] == 0), "pulse does not start and end at zero FF")
    for key, field in zip(("position", "velocity", "stiffness", "damping", "max_effort"), (ref, dref, kp, kd, cap)):
        check(ep, np.all(field == field[0]), f"MIT {key} changes within pulse recording")
    check(ep, np.all(cap > 0) and np.all(kp >= 0) and np.all(kd >= 0), "invalid gain or torque cap")
    changed_t, changed_j = np.where(np.diff(ff, axis=0) != 0)
    require(len(changed_t) == 2 and changed_j[0] == changed_j[1],
            f"expected 2 MIT effort edges on one axis, got {list(zip(changed_t.tolist(), changed_j.tolist()))}")
    j = int(changed_j[0])
    issued_idx = changed_t + 1
    amp = float(ff[issued_idx[0], j])
    axis = NAMES[j]
    ep.update(axis=axis, effort_Nm=amp, peak_to_peak_dq_rad_s=float(np.ptp(dq[:, j])))
    check(ep, ep["peak_to_peak_dq_rad_s"] > 1e-5, "feedback velocity did not change above one LSB")
    delay_ms = axes[axis]["delay_ms"]
    require(len(declared) == 2, f"expected two truth edges, got {len(declared)}")
    # Infer the pulse state at each feedback sample without using the declared delay.
    # Quantization of q and dq propagates through the two PD gains. Clipping is 1-Lipschitz.
    pd = kp * (ref - q) + kd * (dref - dq)
    tol = abs(kp) * 0.5e-6 + abs(kd) * 0.5e-5 + 1e-9
    inactive_torque = np.clip(pd[:, j], -cap[:, j], cap[:, j])
    active_torque = np.clip(pd[:, j] + amp, -cap[:, j], cap[:, j])
    off = abs(tau[:, j] - inactive_torque) <= tol[:, j]
    on = abs(tau[:, j] - active_torque) <= tol[:, j]
    ep["ambiguous_torque_samples"] = int((off & on).sum())
    ep["unmatched_torque_samples"] = int((~off & ~on).sum())
    check(ep, not ep["unmatched_torque_samples"], "some target-axis tau values fit neither pulse state")
    indices = np.flatnonzero(off ^ on)
    observed = on[indices]
    switches = np.flatnonzero(np.diff(observed)) + 1
    require(len(switches) == 2 and not observed[0] and not observed[-1],
            f"applied torque does not have exactly one observable pulse (found {len(switches)} edges)")
    # Test every state frame and all 16 torques, including passive axes and transitions.
    applied_ns = ts[issued_idx] + int(round(delay_ms * MS))
    expected_ff = np.zeros_like(ff)
    expected_ff[(ts >= applied_ns[0]) & (ts < applied_ns[1]), j] = amp
    errors = abs(tau - np.clip(pd + expected_ff, -cap, cap))
    ep["max_abs_error_Nm"] = float(errors.max())
    ep["max_quantization_allowance_Nm"] = float(tol.max())
    ep["out_of_tolerance_axis_samples"] = int((errors > tol).sum())
    check(ep, not ep["out_of_tolerance_axis_samples"], "command, injected lag and PD do not explain all 16 torques")
    ep["edges"] = []
    for phase, cmd_i, switch, expected in zip(("on", "off"), issued_idx, switches, declared):
        old, new = int(indices[switch - 1]), int(indices[switch])
        issue = int(ts[cmd_i])
        left, right = int(ts[old]), int(ts[new])
        injected = issue + int(round(delay_ms * MS))
        edge = dict(phase=phase, issued_board_ns=issue, issued_host_mono_ns=int(cmd_clock[cmd_i, 1]),
                    previous_FF_Nm=float(ff[cmd_i - 1, j]), new_FF_Nm=float(ff[cmd_i, j]),
                    last_old_torque_board_ns=left, first_new_torque_board_ns=right,
                    old_torque_Nm=float(tau[old, j]), new_torque_Nm=float(tau[new, j]),
                    delay_bracket_ms=[(left - issue) / MS, (right - issue) / MS],
                    injected_delay_ms=delay_ms, declared_applied_board_ns=expected["applied_board_ns"])
        ep["edges"].append(edge)
        for key, actual in (("joint", axis), ("phase", phase), ("issued_board_ns", issue),
                            ("applied_board_ns", injected), ("previous_effort_nm", edge["previous_FF_Nm"]),
                            ("effort_nm", edge["new_FF_Nm"])):
            check(ep, expected[key] == actual, f"{phase} {key}: declaration {expected[key]!r}, wire/model {actual!r}")
        check(ep, left < injected <= right, f"{phase} declared delay outside sampled torque edge")
        check(ep, right - left == SAMPLING_MS["state"] * MS, f"{phase} edge unresolved at one feedback period")
        if right == injected:
            for key, wire, allowance in (
                ("q_before_integration_rad", q[new, j], 0.5e-6 + 1e-12),
                ("dq_before_integration_rad_s", dq[new, j], 0.5e-5 + 1e-12),
                ("pd_nm", pd[new, j], tol[new, j]),
                ("ctrl_nm", tau[new, j], 1e-9),
                ("actuator_force_nm", tau[new, j], 1e-9),
            ):
                check(ep, abs(expected[key] - wire) <= allowance, f"{phase} {key} disagrees with wire data")


def audit_session(root, name, truth):
    folder = root / name
    meta = json.loads((folder / "session.json").read_text())
    capture = json.loads((folder / "capture.json").read_text())
    declarations = defaultdict(list)
    for item in truth["releases"][name]:
        declarations[item["segment"]].append(item)
    s = {"failures": [], "session_id": meta["session_id"], "boot_id": meta["boot_id"], "episodes": []}
    declared_clock = truth["clocks_ns"][name]
    check(s, meta.get("clocks_ns") == declared_clock, "session and oracle clock origins disagree")
    check(s, meta.get("source_kind") == "synthetic" and meta.get("transport") == "offline_simulation",
          "source/transport label mismatch")
    check(s, meta.get("device") == "P30W-C0-HW0D3", "unexpected robot variant")
    check(s, meta["urdf_sha256"] == sha(Path(meta["urdf"]).read_bytes()), "URDF hash mismatch")
    files = sorted((folder / "raw").glob("*.jsonl.gz"))
    segments = [int(f.name.split(".")[0]) for f in files]
    check(s, bool(files) and set(segments) == set(declarations) and len(segments) == len(set(segments)),
          "closed shard IDs do not match declared episodes")
    check(s, capture.get("state") == "stopped" and capture.get("closed_segments") == len(files),
          "capture manifest inconsistent with closed files")
    for f, segment in zip(files, segments):
        ep = {"segment": segment, "file": str(f.relative_to(root)), "failures": []}
        s["episodes"].append(ep)
        try:
            inspect_episode(ep, f, declarations[segment], truth["changed_axes"])
            for clock, origin in declared_clock.items():
                key = clock.removesuffix("_start")
                start, end = ep["clock_bounds_ns"][key]
                expected = origin + (segment - 1) * truth["epoch_spacing_ms"] * MS
                check(ep, start == expected, f"{key} origin/segment spacing disagrees with raw packets")
                if key == "board":
                    check(ep, end - start == truth["episode_duration_ms"] * MS, "wrong recording duration")
            plan = truth["schedule"][name][segment - 1]
            check(ep, plan["joint"] == ep["axis"] and plan["effort_nm"] == ep["effort_Nm"],
                  "scheduled stimulus differs from original MIT command")
        except Exception as exc:
            ep["failures"].append(f"{type(exc).__name__}: {exc}")
        ep["status"] = "failed" if ep["failures"] else "passed"
    eps = s["episodes"]
    s["per_axis"] = {}
    for axis in NAMES:
        rows = [ep for ep in eps if ep.get("axis") == axis]
        amps = [ep["effort_Nm"] for ep in rows]
        s["per_axis"][axis] = dict(pulses=len(rows), signed_efforts_Nm=amps,
                                    observed_torque_edges=sum(len(ep.get("edges", [])) for ep in rows),
                                    delay_brackets_ms=[e["delay_bracket_ms"] for ep in rows for e in ep.get("edges", [])])
        check(s, len(rows) >= 2 and min(amps, default=0) < 0 < max(amps, default=0),
              f"{axis} lacks independent pulses of both signs")
    s["packet_counts"] = dict(sum((Counter(ep.get("rows", {})) for ep in eps), Counter()))
    s["clock_bounds_ns"] = {}
    for k in ("board", "host_mono", "host_unix"):
        bounds = [ep["clock_bounds_ns"][k] for ep in eps if "clock_bounds_ns" in ep]
        if bounds:
            s["clock_bounds_ns"][k] = [bounds[0][0], bounds[-1][1]]
            check(s, all(a[1] < b[0] for a, b in zip(bounds, bounds[1:])), f"{k} episode spans overlap")
    return s


def cross_session(report):
    train, holdout = (report["sessions"][name] for name in SESSIONS)
    c = report["cross_session"]
    check(c, train["session_id"] != holdout["session_id"] and train["boot_id"] != holdout["boot_id"],
          "session or boot ID repeated")
    for clock in ("board", "host_mono", "host_unix"):
        check(c, train["clock_bounds_ns"][clock][1] < holdout["clock_bounds_ns"][clock][0],
              f"train/holdout {clock} spans not disjoint or unordered")
    eps = train["episodes"] + holdout["episodes"]
    for field in ("raw_sha256", "state_q_dq_tau_sha256"):
        values_ = [ep.get(field) for ep in eps]
        c[field + "_unique_count"] = len(set(values_) - {None})
        check(c, None not in values_ and len(set(values_)) == len(eps), f"missing/repeated {field}")
    for field in ("imu_values_sha256", "initial_reference_q_sha256"):
        lhs, rhs = ({ep.get(field) for ep in s["episodes"]} for s in (train, holdout))
        c[field + "_overlap_count"] = len(lhs & rhs)
        check(c, None not in (lhs | rhs) and not (lhs & rhs), f"missing or shared train/holdout {field}")
    check(c, [ep.get("axis") for ep in train["episodes"]] != [ep.get("axis") for ep in holdout["episodes"]],
          "train/holdout pulse order is identical")
    for axis in NAMES:
        lhs, rhs = (s["per_axis"][axis]["signed_efforts_Nm"] for s in (train, holdout))
        check(c, set(map(abs, lhs)).isdisjoint(map(abs, rhs)), f"{axis} repeats pulse magnitude across sessions")
        check(c, list(np.sign(lhs)) != list(np.sign(rhs)), f"{axis} repeats the within-axis sign order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=HERE / "fixtures")
    parser.add_argument("--out", type=Path, default=HERE / "原始报文核验.json")
    a = parser.parse_args()
    report = dict(source_kind="synthetic", verifier_sha256=sha(Path(__file__).read_bytes()),
                  clock="board send_time_ns; host monotonic and Unix receive clocks checked separately",
                  method="Original raw/*.jsonl.gz SDK payloads only. Clipped PD+FF torque, 1e-6 rad and "
                         "1e-5 rad/s rounding. Each delay bracket is (last old, first new] relative to MIT issue. "
                         "State fingerprints use only decoded q, dq and tau. IMU fingerprints exclude clocks. "
                         "This is sampled model torque, not an independent hardware observation.",
                  failures=[], sessions={}, cross_session={"failures": []})
    try:
        raw = (a.fixtures / "truth.json").read_bytes()
        report["truth_sha256"] = sha(raw)
        truth = json.loads(raw)
        check(report, truth["source_kind"] == "synthetic" and set(truth["changed_axes"]) == set(NAMES),
              "truth does not declare the 16-axis synthetic model")
        for name in SESSIONS:
            try:
                report["sessions"][name] = audit_session(a.fixtures, name, truth)
            except Exception as exc:
                report["failures"].append(f"{name}: {type(exc).__name__}: {exc}")
        cross_session(report)
    except Exception as exc:
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    sessions = report["sessions"].values()
    episodes = [ep for s in sessions for ep in s["episodes"]]
    report["failure_count"] = sum(len(obj["failures"]) for obj in [report, report["cross_session"], *sessions, *episodes])
    report["episodes"] = len(episodes)
    report["passed_episodes"] = sum(ep["status"] == "passed" for ep in episodes)
    report["observed_edges"] = sum(len(ep.get("edges", [])) for ep in episodes)
    report["status"] = "failed" if report["failure_count"] else "passed"
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"{report['status']} — {report['passed_episodes']}/{report['episodes']} episodes, "
          f"{report['observed_edges']} sampled edges, {report['failure_count']} failures — {a.out}")
    return int(bool(report["failure_count"]))


if __name__ == "__main__":
    sys.exit(main())
