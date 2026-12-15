"""Measure distinguishability of hypothetical release thresholds on recorded drive prefixes only."""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import statistics

from replay_two_turns import MS, load_trace, relative
from auto_action_drive import PERIOD_NS
from auto_action_turn import FINE_IMU_MAX_AGE_NS, FINE_RELEASE_POLL_NS, v2_release_window
from validate_recoil_transfer import TRIALS


# Integer tenths avoid a cumulative floating point step error.
TARGETS = [i/10 for i in range(50, 551)]
STEPS = (1, 2, 3, 5, 10)


def as_of(hosts, begin, end, period, phase):
    """Index by host receipt; never interpolate a future board packet."""
    for now in range(begin + phase, end, period):
        idx = bisect_right(hosts, now) - 1
        if idx >= 0:
            yield now, idx, now - hosts[idx]


def first_crossings(samples, progress, offset):
    """Monotone thresholds, nonmonotone IMU. Stale decision frames stay unavailable."""
    selected, ages, margins = [], [], []
    for _, idx, age in samples:
        if age < 0:
            raise ValueError("A response cannot precede its receipt")
        while len(selected) < len(TARGETS):
            threshold = TARGETS[len(selected)] + offset
            if progress[idx] < threshold:
                break
            valid = age <= FINE_IMU_MAX_AGE_NS
            selected.append(idx if valid else None)
            if valid:
                ages.append(age / MS)
                margins.append(progress[idx] - threshold)
        if len(selected) == len(TARGETS):
            break
    if len(selected) != len(TARGETS):
        raise ValueError("Recorded movement ends before the last threshold")
    return selected, ages, margins


def pair_counts(selected):
    counts = {}
    for step in STEPS:
        pairs = [(a, b) for a, b in zip(selected, selected[step:]) if a is not None and b is not None]
        same = sum(a == b for a, b in pairs)
        counts[str(step/10)] = dict(same_sample=same, eligible_pairs=len(pairs),
                                    excluded_pairs=len(selected) - step - len(pairs))
    return counts


def inspect_trial(trial, expected_uuid):
    direction = 1 if "左" in trial.name else -1
    trace, tail = load_trace(trial, target=direction * 60)
    if (trace.uuid != expected_uuid or trace.cut != tail["sdk_decision"]["board_ns"]
            or set(trace.sent.values()) != {0., direction * .18}):
        raise ValueError(f"Source identity or historical motion mismatch: {trial}")
    journal = [json.loads(line) for line in (trial/"commands.jsonl").read_bytes().splitlines()]
    start = next(e["host_mono_ns"] for e in journal if e["event"] == "sent" and e["phase"] == "move")
    stop = next(e["host_mono_ns"] for e in journal if e["event"] == "send_attempt" and e["phase"] in ("post", "abort"))
    # The two subscribers share a host clock but have different receipt timestamps.
    # The uniform clocks use only the independent recorder's receipt stream.
    first = trace.ts.index(trace.ref_board)
    last = trace.ts.index(trace.cut)
    hosts = trace.hosts[first:last]
    boards = trace.ts[first:last]
    progress = [direction * relative(yaw, trace.ref_yaw) for yaw in trace.yaws[first:last]]
    if max(b-a for a, b in zip(hosts, hosts[1:])) > FINE_IMU_MAX_AGE_NS:
        raise ValueError("A host gap exceeds the fresh IMU budget")
    index = {stamp:i for i, stamp in enumerate(boards)}
    online = [(e["host_mono_ns"], index[e["board_ns"]], e["host_mono_ns"] - e["receive_mono_ns"])
              for e in journal if e["event"] == "turn_imu" and e["stage"] == "slow" and e["board_ns"] in index]
    low, high = v2_release_window(direction * 60)
    offset = (low+high)/2 - 60
    report = dict(trial=trial.name, run_uuid=trace.uuid, sign=direction, release_offset_deg=offset,
                  motion_start_host_ns=start, zero_attempt_host_ns=stop, excluded_cut_board_ns=trace.cut,
                  prefix_max_host_gap_ms=max(b-a for a, b in zip(hosts, hosts[1:]))/MS,
                  prefix_max_board_gap_ms=max(b-a for a, b in zip(boards, boards[1:]))/MS,
                  sha256={name:hashlib.sha256((trial/name).read_bytes()).hexdigest()
                          for name in ("trial.json", "commands.jsonl", "data/raw.jsonl.gz")})
    for key, period in (("sdk_logged", None), ("uniform_100ms", PERIOD_NS), ("uniform_10ms", FINE_RELEASE_POLL_NS)):
        phases = []
        for phase in range(1 if period is None else period // MS):
            samples = online if period is None else list(as_of(hosts, start, stop, period, phase*MS))
            selected, ages, margins = first_crossings(samples, progress, offset)
            record = dict(phase_ms=phase, pairs=pair_counts(selected), excluded_targets=selected.count(None),
                          max_age_ms=max(ages), max_overshoot_deg=max(margins),
                          p95_overshoot_deg=sorted(margins)[math.ceil(.95*len(margins))-1])
            if not phase:
                # Validate independently by searching the original chronological list from scratch.
                for target, expected in zip(TARGETS, selected):
                    _, idx, age = next(s for s in samples if progress[s[1]] >= target + offset)
                    if expected != (idx if age <= FINE_IMU_MAX_AGE_NS else None):
                        raise ValueError("First-crossing search failed")
                record["board_ns_by_target"] = [boards[i] if i is not None else None for i in selected]
            phases.append(record)
        report[key] = phases
    return report


def aggregate(trials, key):
    phases = []
    for group in zip(*(r[key] for r in trials)):
        counts = {}
        for step in group[0]["pairs"]:
            rows = [entry["pairs"][step] for entry in group]
            total = sum(r["eligible_pairs"] for r in rows)
            same = sum(r["same_sample"] for r in rows)
            counts[step] = dict(same_sample=same, eligible_pairs=total, same_pct=100*same/total)
        phases.append(counts)
    return dict(phase_zero=phases[0], across_phases={k:dict(
        min_pct=min(p[k]["same_pct"] for p in phases), median_pct=statistics.median(p[k]["same_pct"] for p in phases),
        max_pct=max(p[k]["same_pct"] for p in phases), all_phase_same=sum(p[k]["same_sample"] for p in phases),
        all_phase_pairs=sum(p[k]["eligible_pairs"] for p in phases)) for k in phases[0]},
        max_overshoot_deg=max(phase["max_overshoot_deg"] for r in trials for phase in r[key]),
        max_age_ms=max(phase["max_age_ms"] for r in trials for phase in r[key]),
        excluded_target_observations=sum(phase["excluded_targets"] for r in trials for phase in r[key]))


def analyze(session):
    trials = [inspect_trial(session/"自动补录"/name, uuid) for name, uuid in TRIALS.items()]
    summaries = {k:aggregate(trials, k) for k in ("sdk_logged","uniform_100ms","uniform_10ms")}
    return dict(session=str(session), target_magnitudes_deg=TARGETS, sampling=summaries,
                assumptions=[
                    "Only historical ±0.18 rad/s constant-direction drive before the historical release sample. No extrapolation.",
                    "This offline threshold study transfers the observed 60° v2 directional offset to 5.0°–55.0°. It does not execute a turn, extend supported profiles, or estimate final angle.",
                    "Frequencies describe observations only. Uniform host polls use the newest recorder packet already received, on a grid starting at the first move send plus each integer-ms phase in the period.",
                    "sdk_logged uses actual controller samples. Time from receipt to the turn_imu log is a conservative age bound. The subscribers receive at different times.",
                    "If a first crossing is older than 20 ms it stays unavailable. All overlapping threshold pairs separated by the given step are compared, with no downsampling.",
                    "A collision means identical board sample at the first observed crossing. Different samples need not result in distinguishable mechanical motion. Phase sweeps reuse the same trajectories.",
                ], script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.session.resolve())
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(json.dumps(report["sampling"], indent=2))
