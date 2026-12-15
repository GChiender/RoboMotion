#!/usr/bin/env python3
"""Generate and audit the third prespecified synthetic P30W session entirely offline.

Run with the local p30-sim2sim Python and a NEW output directory. The schedule
is written before MuJoCo integration. The old physics and SDK encoder are reused.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "全轴合成验证"
sys.path.insert(0, str(PREVIOUS))
import generate
import oracle16 as sim
import verify_raw as raw

SPLIT = "holdout"
IDENT = "full16-v2-independent-action-20261210"
BOOT = "sim-boot-2dc137fa-a417-4b66-842b-8bc4df7a1a54"
CLOCK = dict(board_start=22_000_000_000_000, host_mono_start=21_000_000_000_000,
             host_unix_start=1_803_000_000_000_000_000)
ON, OFF, END, SPACING = 264, 1368, 1620, 7000
ORDER = ([2, 15, 5, 8, 11, 0, 13, 6, 9, 3, 14, 4, 12, 1, 7, 10],
         [6, 12, 3, 10, 1, 14, 8, 5, 15, 2, 7, 13, 0, 11, 4, 9])
MS = 1_000_000


def plan():
    actions = []
    for repeat, order in enumerate(ORDER):
        assert sorted(order) == list(range(16))
        for axis in order:
            magnitude = (4.875 if axis % 4 == 3 else 10.375) + 0.09375 * axis + 0.5625 * repeat
            sign = -1 if ((axis // 4) + repeat) % 2 else 1
            actions.append(dict(joint=sim.NAMES[axis], effort_nm=sign * magnitude,
                                posture_offset_rad=-0.045 + 0.001 * axis + 0.004 * repeat))
    return actions


def make_shard(args):
    # These are process-local protocol inputs to the existing independent plant kernel.
    sim.ON_MS, sim.OFF_MS, sim.END_MS, sim.SPACING_MS = ON, OFF, END, SPACING
    sim.CLOCKS = {SPLIT: CLOCK}
    stage, out, i, action, xml = args
    _, edges = sim.experiment((stage, SPLIT, i, action, xml))
    base = f"{i:06d}"
    generate.write_shard((stage / SPLIT / (base + ".npz"), out / SPLIT / "raw" / (base + ".jsonl.gz"),
                          CLOCK, (i - 1) * SPACING * MS))
    return edges


def make(out):
    out.mkdir(exist_ok=False, parents=True)
    session = out / SPLIT
    (session / "raw").mkdir(parents=True)
    actions = plan()
    xml = sim.ARCHIVE / "model.xml"
    model_hash = raw.sha(xml.read_bytes())
    assert model_hash == json.loads((xml.parent / "model_checks.json").read_text())["generated_model_sha256"]
    spec = dict(source_kind="synthetic", changed_axes=sim.TRUTH, schedule={SPLIT: actions},
                clocks_ns={SPLIT: CLOCK}, session_id=IDENT, boot_id=BOOT,
                epoch_spacing_ms=SPACING, pulse_on_ms=ON, pulse_off_ms=OFF, episode_duration_ms=END,
                settling_ms=4000, kernel_step_ms=1000*sim.DT, model_xml_sha256=model_hash,
                mujoco_version=sim.mujoco.__version__, source_sha256={str(p.relative_to(HERE.parent)):
                    raw.sha(p.read_bytes()) for p in (Path(__file__).resolve(), PREVIOUS / "oracle16.py",
                    HERE.parent / "oracle.py", PREVIOUS / "generate.py", HERE.parent / "make_fixtures.py",
                    PREVIOUS / "verify_raw.py")}, audit_criteria=dict(
                    baseline_ms=30, max_abs_dq_before_on_rad_s=0.02, max_peak_to_peak_q_before_on_rad=0.0015,
                    expected_feedback_period_ms=2))
    generate.dump(out / "prespecified.json", spec)
    generate.dump(session / "session.json", dict(
        event="session_start", source_kind="synthetic", device="P30W-C0-HW0D3", session_id=IDENT,
        boot_id=BOOT, transport="offline_simulation", host_mono_ns=CLOCK["host_mono_start"],
        host_unix_ns=CLOCK["host_unix_start"], clocks_ns=CLOCK, urdf=str(generate.URDF),
        urdf_sha256=raw.sha(generate.URDF.read_bytes()), command_events=dict(pre_ms=100, post_ms=154, group_ms=30)))
    print(f"Protocol SHA256 {raw.sha((out / 'prespecified.json').read_bytes())}", flush=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=8) as pool:
        stage = Path(tmp)
        (stage / SPLIT).mkdir()
        jobs = [(stage, out, i, action, xml) for i, action in enumerate(actions, 1)]
        edges = [edge for episode in pool.map(make_shard, jobs) for edge in episode]
    generate.dump(out / "truth.json", dict(**spec, releases={SPLIT: edges}))
    end = ((len(actions)-1)*SPACING + END)*MS + 4000
    with (session / "events.jsonl").open("x") as f:
        for label, delta in (("capture_start", 0), ("capture_stop", end)):
            f.write(json.dumps(dict(event=label, host_mono_ns=CLOCK["host_mono_start"] + delta,
                                    host_unix_ns=CLOCK["host_unix_start"] + delta)) + "\n")
    generate.dump(session / "capture.json", dict(state="stopped", closed_segments=len(actions)))
    print("Raw shards complete; extracting command events offline.", flush=True)
    generate.compare(session)


def posture_and_rest(path, first, release, axis, posture):
    """Check target pose and resting speed directly from frames before the first pulse."""
    before = []
    reference = None
    with gzip.open(path, "rb") as source:
        for line in source:
            _, _, topic, payload = json.loads(line)
            stream = raw.TOPICS[topic]
            if stream not in ("target", "state"):
                continue
            import io
            msg = raw.TYPES[topic].decode(io.BytesIO(bytes.fromhex(payload)))
            if msg.send_time_ns >= release:
                break
            if stream == "target" and reference is None:
                assert msg.send_time_ns == first
                reference = np.asarray(msg.position)
            if stream == "state" and msg.send_time_ns >= release-30*MS:
                before.append([int(msg.send_time_ns), msg.position[axis], msg.velocity[axis]])
    desired = np.tile([0, 0.4+posture, -1+posture, 0], 4)
    assert reference is not None and np.allclose(reference, desired, rtol=0, atol=1e-12)
    expected = list(range(release-30*MS, release, 2*MS))
    assert [t for t, _, _ in before] == expected
    result = dict(baseline_samples=len(before), q_range_rad=float(np.ptp([q for _, q, _ in before])),
                  max_abs_dq_rad_s=max(abs(dq) for _, _, dq in before),
                  initial_reference_rad=reference.tolist())
    assert result["q_range_rad"] <= 0.0015 and result["max_abs_dq_rad_s"] <= 0.02, result
    return result


def audit(out):
    truth = json.loads((out / "truth.json").read_text())
    preset = json.loads((out / "prespecified.json").read_text())
    assert preset == {k:v for k,v in truth.items() if k != "releases"}
    assert preset["schedule"][SPLIT] == plan()
    s = raw.audit_session(out, SPLIT, truth)
    raw.require(not s["failures"], str(s["failures"]))
    assert len(s["episodes"]) == 32
    for ep, action in zip(s["episodes"], plan()):
        raw.require(not ep["failures"], f"{ep['file']}: {ep['failures']}")
        on, off = ep["edges"]
        first = ep["clock_bounds_ns"]["board"][0]
        assert on["issued_board_ns"] - first == ON * MS and off["issued_board_ns"] - first == OFF * MS
        for edge in ep["edges"]:
            assert edge["delay_bracket_ms"] == [edge["injected_delay_ms"]-2, edge["injected_delay_ms"]]
        ep["pulse_width_ms"] = (off["issued_board_ns"] - on["issued_board_ns"]) // MS
        ep["onset_baseline"] = posture_and_rest(out / ep["file"], first, on["issued_board_ns"],
                                                sim.NAMES.index(ep["axis"]), action["posture_offset_rad"])
    # Compare raw-derived fingerprints, clocks and stimuli with both historical captures.
    prev = json.loads((PREVIOUS / "原始报文核验.json").read_text())["sessions"]
    s["previous_capture_checks"] = []
    for name, old in prev.items():
        assert old["session_id"] != s["session_id"] and old["boot_id"] != s["boot_id"]
        for clock, (start, _) in s["clock_bounds_ns"].items():
            assert start > old["clock_bounds_ns"][clock][1]
        for field in ("initial_reference_q_sha256", "raw_sha256", "state_q_dq_tau_sha256", "imu_values_sha256"):
            assert {e[field] for e in old["episodes"]}.isdisjoint(e[field] for e in s["episodes"])
        assert [e["axis"] for e in old["episodes"]] != [e["axis"] for e in s["episodes"]]
        for axis, row in s["per_axis"].items():
            assert set(map(abs,row["signed_efforts_Nm"])).isdisjoint(map(abs,old["per_axis"][axis]["signed_efforts_Nm"]))
        s["previous_capture_checks"].append(name)
    s["prespecified_sha256"] = raw.sha((out / "prespecified.json").read_bytes())
    s["truth_sha256"] = raw.sha((out / "truth.json").read_bytes())
    s["prior_raw_audit_sha256"] = raw.sha((PREVIOUS / "原始报文核验.json").read_bytes())
    s["status"] = "passed"
    generate.dump(out / "原始报文核验.json", s)
    print("32/32 opposite-sign pulses at stable onsets; 64/64 sampled torque edges agree with injected lags. "
          f"Raw capture: {out / SPLIT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory, or existing directory with --audit-only")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.audit_only:
        make(out)
    audit(out)
