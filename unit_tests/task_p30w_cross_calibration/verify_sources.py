#!/usr/bin/python3
"""Audit the two archived real sources and the two independent synthetic captures."""

import argparse
import gzip
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "实验"
ARCHIVE = EXP / "P30W_IMU_运动控制对照/同指令动力学对照"
URDF = (
    EXP
    / "P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf"
)
sys.path.insert(0, str(ROOT / "Tools/p30w_motion"))
from command_events import decoded, load_window

MS = 1_000_000
MIT = "latentos/joint_command_mit"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def full_recording(directory):
    first = last = None
    first_mono = last_mono = None
    changes = count = 0
    previous = None
    hashes = {}
    for file in sorted(directory.glob("*/telemetry.jsonl.gz")):
        hashes[str(file.relative_to(EXP))] = sha(file)
        with gzip.open(file, "rb") as f:
            for row in f:
                if b'"latentos/joint_command_mit"' not in row:
                    continue
                _, mono, topic, payload = json.loads(row)
                assert topic == MIT
                send, values = decoded(topic, payload)
                control = values[:, :-1]
                if previous is None:
                    first, first_mono = send, mono
                else:
                    assert send > last and mono >= last_mono
                    changes += int(not np.array_equal(control, previous))
                previous, last, last_mono = control, send, mono
                count += 1
    assert first is not None and last > first
    return dict(
        raw_sha256=hashes,
        mit_frames=count,
        nonheartbeat_changes=changes,
        board_publication_ns=[first, last],
        host_receive_mono_ns=[first_mono, last_mono],
    )


def real_sources():
    original = runpy.run_path(str(ARCHIVE / "select_window.py"))
    primary = read(ARCHIVE / "selection.json")
    known = primary["local_store_verification"]["postgres_runs"]
    identity = ["static-150", "p30w-1796886358566481902-000002"]
    origin_logs = [
        EXP / "P30W_can3_相机_20261210T055907Z/采集_20261209_223702/events.log",
        EXP / "P30W_自动入库_20261210T070552Z/events.log",
    ]
    results = []
    endpoints = set()
    for directory, key, log in zip([ARCHIVE, ARCHIVE / "supplemental_joint"], identity, origin_logs):
        spec = read(directory / "selection.json")
        raw = EXP / spec["raw_segment"]
        window = directory / "window.npz"
        assert sha(window) == spec["window_sha256"] and sha(raw) == spec["raw_segment_sha256"]
        with np.load(window, allow_pickle=False) as w:
            native = original["verify_window"](w, raw)
            assert (int(w["t0_ns"]), int(w["t1_ns"])) == (spec["t0_ns"], spec["t1_ns"])
        session = full_recording(EXP / spec["source_directory"])
        assert session["mit_frames"] == primary["sessions"][spec["source_directory"]]["mit_frames"]
        assert session["nonheartbeat_changes"] == 0
        label = "已核对 P30W 主机身份，连接 "
        endpoints.add(next(s.split(label, 1)[1] for s in log.read_text().splitlines() if label in s))
        assert known[key]["device"] == "P30W-C0-HW0D3"
        results.append(
            dict(
                source_kind="recorded",
                source_directory=spec["source_directory"],
                selected_shard=spec["raw_segment"],
                selected_shard_sha256=sha(raw),
                selection=str((directory / "selection.json").relative_to(ROOT)),
                selection_sha256=sha(directory / "selection.json"),
                window=str(window.relative_to(ROOT)),
                window_sha256=sha(window),
                window_board_ns=[spec["t0_ns"], spec["t1_ns"]],
                observed=native,
                full_recording=session,
                capture_identity_log=str(log.relative_to(ROOT)),
                archive_database_run=key,
                device=known[key]["device"],
            )
        )
    assert len(endpoints) == 1
    assert (
        results[0]["full_recording"]["board_publication_ns"][1]
        < results[1]["full_recording"]["board_publication_ns"][0]
    )
    assert set(results[0]["full_recording"]["raw_sha256"].values()).isdisjoint(
        results[1]["full_recording"]["raw_sha256"].values()
    )
    alias, actual = next(iter(primary["duplicate_sessions"].items()))
    copy_hashes = [sha(p) for p in sorted((EXP / alias).glob("*/telemetry.jsonl.gz"))]
    assert actual == results[0]["source_directory"]
    assert copy_hashes == list(results[0]["full_recording"]["raw_sha256"].values())
    return {
        "urdf": str(URDF.relative_to(ROOT)),
        "urdf_sha256": sha(URDF),
        "real_sessions": results,
        "excluded_byte_identical_copy": {
            "source": alias,
            "matches": actual,
            "matched_raw_shards": len(copy_hashes),
        },
    }


def synthetic_sessions(fixtures):
    truth = read(fixtures / "truth.json")
    checked = {}
    raw_hashes = {}
    windows = {}
    for name, declared in truth["releases"].items():
        s = fixtures / name
        assert read(s / "session.json")["source_kind"] == "synthetic" and read(s / "session.json")[
            "urdf_sha256"
        ] == sha(URDF)
        out = s / "command_events"
        raw_hashes[name] = {p.name: sha(p) for p in sorted((s / "raw").glob("*.jsonl.gz"))}
        descriptors = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        assert len(descriptors) == len(declared)
        checked[name] = []
        windows[name] = []
        for event, release in zip(descriptors, declared):
            ep = out / "events" / event["id"]
            w = load_window(out, event)
            with np.load(ep / "window.npz", allow_pickle=False) as saved:
                assert set(saved.files) == set(w)
                for k, v in w.items():
                    np.testing.assert_array_equal(saved[k], v)
            assert w["dynamics_eligible"] and not (
                event["partial_before"] or event["partial_after"] or event["gaps"]
            )
            [change] = event["changes"]
            assert (
                change["field"] == "effort"
                and change["joint"] == release["joint"]
                and change["after"] == release["effort_nm"]
            )
            j = w["joint_names"].tolist().index(change["joint"])
            rel = change["send_ns"]
            # MIT torque excluding the known velocity-feedback term recovers the applied feedforward step.
            feedback = w["send_ns"] >= rel
            kd = w["raw_target"][0, j, 4]
            measured_ff = w["tau"][feedback, j] + kd * w["dq"][feedback, j]
            active = abs(measured_ff) > abs(release["effort_nm"]) / 2
            onset = int(w["send_ns"][feedback][np.flatnonzero(active)[0]])
            injected = truth["changed_axes"][change["joint"]]["delay_ms"]
            assert onset == rel + injected * MS
            expected_ff = np.where(w["send_ns"][feedback] >= onset, release["effort_nm"], 0)
            assert np.max(np.abs(measured_ff - expected_ff)) <= 1e-5
            [response] = read(ep / "response.json")["joints"]
            assert response["real"]["status"] == "estimated"
            lo, hi = response["real"]["interval_ms"]
            assert float(lo) <= injected <= hi
            assert np.ptp(w["dq"][:, j]) > 0.2
            windows[name].append((int(w["t0_ns"]), int(w["t1_ns"])))
            checked[name].append(
                dict(
                    event=event["id"],
                    axis=change["joint"],
                    issued_board_ns=rel,
                    applied_board_ns=onset,
                    injected_delay_ms=injected,
                    measured_motion_interval_ms=[lo, hi],
                    signed_command_step_Nm=release["effort_nm"],
                    peak_to_peak_dq_rad_s=float(np.ptp(w["dq"][:, j])),
                    input_window_sha256=sha(ep / "window.npz"),
                )
            )
        assert all(a[1] < b[0] for a, b in zip(windows[name], windows[name][1:]))
    assert set(raw_hashes["synthetic_train"].values()).isdisjoint(raw_hashes["synthetic_holdout"].values())
    assert windows["synthetic_train"][-1][1] < windows["synthetic_holdout"][0][0]
    return {
        "synthetic_truth_file_sha256": sha(fixtures / "truth.json"),
        "sessions": checked,
        "closed_raw_sha256": raw_hashes,
        "distinct_temporal_windows": windows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["recorded", "synthetic"])
    p.add_argument("--fixtures", type=Path, default=HERE / "fixtures")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = real_sources() if args.mode == "recorded" else synthetic_sessions(args.fixtures)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("Verified", args.mode, args.out)
