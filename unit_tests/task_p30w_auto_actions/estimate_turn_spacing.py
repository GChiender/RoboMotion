"""Offline separation of predicted terminal angles for two recorded ±60° drive prefixes per side."""
import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path

from inspect_turn_resolution import TARGETS, TRIALS, MS, as_of, first_crossings, load_trace, relative
from auto_action_turn import FINE_RELEASE_POLL_NS, v2_release_window


def measured_prefix(trial, uuid, direction):
    trace, tail = load_trace(trial, 60 * direction)
    if (trace.uuid != uuid or trace.cut != tail["sdk_decision"]["board_ns"]
            or set(trace.sent.values()) != {0., direction * .18}):
        raise ValueError(f"Wrong drive source: {trial}")
    journal = [json.loads(line) for line in (trial / "commands.jsonl").read_text().splitlines()]
    first = next(e["host_mono_ns"] for e in journal if e["event"] == "sent" and e["phase"] == "move")
    last = bisect_left(trace.ts, trace.cut)
    hosts = trace.hosts[:last]
    angles = [direction * relative(yaw, trace.ref_yaw) for yaw in trace.yaws[:last]]
    release_offset = sum(v2_release_window(60 * direction))/2 - 60
    releases = []
    for phase_ms in range(FINE_RELEASE_POLL_NS // MS):
        polls = as_of(hosts, first, hosts[-1]+1, FINE_RELEASE_POLL_NS, phase_ms*MS)
        selected, _, _ = first_crossings(polls, angles, release_offset)
        if None in selected:
            raise ValueError("Stale IMU on the release grid")
        releases.append([angles[i] for i in selected])
    loss = -direction * tail["sdk_decision"]["settled_minus_release_deg"]
    return dict(trial=trial.name, uuid=uuid, observed_loss_deg=loss, observed_decision_board_ns=trace.cut), releases


def envelopes(curves, losses):
    # Any of the measured release angles may pair with either same-direction braking tail.
    return [(min(group)-max(losses), max(group)-min(losses)) for group in zip(*curves)]


def separation(bands):
    rows = []
    for step in range(1, 31):
        gaps = [b[0]-a[1] for a, b in zip(bands, bands[step:])]
        worst = gaps.index(min(gaps))
        rows.append(dict(step_deg=step/10, pairs=len(gaps), touching_or_overlapping=sum(g <= 0 for g in gaps),
                         min_gap_deg=min(gaps), worst_lower_target_deg=TARGETS[worst]))
    return rows


def analyze(session, direction):
    side = "左" if direction == 1 else "右"
    donors, releases = [], []
    for name, uuid in TRIALS.items():
        if side in name:
            source, curves = measured_prefix(session/"自动补录"/name, uuid, direction)
            donors.append(source)
            releases.extend(curves)
    if len(donors) != 2:
        raise ValueError("Two same-direction tails required")
    losses = [d["observed_loss_deg"] for d in donors]
    observed = envelopes(releases, losses)
    gap_rows = separation(observed)
    out = dict(direction=direction, donors=donors, phase_and_drive_count=len(releases),
               loss_span_deg=max(losses)-min(losses),
               worst_abs_target_error_deg=max(abs(v-t) for t, band in zip(TARGETS, observed) for v in band),
               first_nonoverlapping_step_deg=next((r["step_deg"] for r in gap_rows if not r["touching_or_overlapping"]), None),
               predicted_bounds_deg=observed, incremental_separation=gap_rows)
    if direction == 1:
        audit = session/"离线仿真/四次回零状态/imu_audit.json"
        row, = [r for r in json.loads(audit.read_text())["trials"] if r["name"] == "原地左转60度_004"]
        if row["anchor_kind"] != "latest_native_received_before_abort_attempt" or row["sdk_decision_angle_deg"] is not None:
            raise ValueError("Expected a separate fault-triggered response")
        fault_loss = row["directional_anchor_minus_settled_deg"]
        stressed = envelopes(releases, [*losses, fault_loss])
        extra = separation(stressed)
        out["stress_only_fault_stop"] = dict(
            uuid=row["run_uuid"], proxy_loss_deg=fault_loss, source_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
            first_nonoverlapping_step_deg=next((r["step_deg"] for r in extra if not r["touching_or_overlapping"]), None),
            worst_abs_target_error_deg=max(abs(v-t) for t, band in zip(TARGETS, stressed) for v in band),
            incremental_separation=extra)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = dict(
        session=str(args.session.resolve()), target_magnitudes_deg=TARGETS,
        method="Finite historical envelope. Each 10 ms grid uses the latest IMU received at the check, with phases 0..9 ms. "
               "Use the same-side v2 offset at every hypothetical target. Pair each crossing with either same-side real "
               "60° release-to-tail loss. Minimum separation = larger target lower bound minus smaller target upper bound.",
        limits="These are overlapping hypothetical cuts through four traces from one session. No new command was sent. "
               "Neither the transferred losses nor the inferred spacing have been verified at smaller angles. "
               "The fault stop uses a recorder proxy instead of an SDK decision and enters the stress case only.",
        directions=[analyze(args.session.resolve(), sign) for sign in (1, -1)])
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
