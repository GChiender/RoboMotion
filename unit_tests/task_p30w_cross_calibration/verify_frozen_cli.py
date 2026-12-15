#!/usr/bin/python3
"""Exercise a frozen positive-control profile through offline validate, including invalid data."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = HERE / "fixtures"
MS = 1_000_000


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_raw(source, destination, label):
    destination.mkdir()
    shutil.copytree(source / "raw", destination / "raw")
    for filename in ["capture.json", "events.jsonl"]:
        shutil.copyfile(source / filename, destination / filename)
    meta = read(source / "session.json")
    meta["capture_id"] = label
    meta["boot_id"] = label
    meta["session_id"] = label
    meta["host_unix_ns"] += 1
    dump(destination / "session.json", meta)
    return meta


def run(motion, profile, result_path, fixture_dir=FIXTURES):
    train = fixture_dir / "synthetic_train"
    holdout = fixture_dir / "synthetic_holdout"
    truth = read(fixture_dir / "truth.json")
    frozen = read(profile)
    before = digest(profile)
    assert set(frozen["calibrated_joints"]) == set(truth["changed_axes"])
    for name, pair in truth["changed_axes"].items():
        assert frozen["parameters"][name] == pair
    assert len(frozen["parameters"]) == 16
    assert all(
        pair == truth["unlisted_axes"]
        for name, pair in frozen["parameters"].items()
        if name not in truth["changed_axes"]
    )
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)

        def invoke(label, options, expected_success, rejected_for=()):
            args = [str(motion), *map(str, options)]
            proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            message = proc.stdout.replace(str(scratch), "<临时目录>")
            results[label] = dict(
                args=[v.replace(str(scratch), "<临时目录>") for v in args[1:]],
                exit_code=proc.returncode,
                output=message.strip(),
            )
            assert (proc.returncode == 0) == expected_success, f"{label}: {message}"
            if rejected_for:
                assert any(term in message for term in rejected_for), f"{label}: {message}"
            return results[label]

        def validate(label, session, model=profile, failure=()):
            out = scratch / (label + "-output")
            r = invoke(
                label,
                ["validate", "--profile", model, "--session", session, "--out", out],
                expected_success=not failure,
                rejected_for=failure,
            )
            if failure:
                assert not out.exists(), f"{label} published an invalid run"
                return
            [report_path] = out.rglob("report.json")
            report = read(report_path)
            r.update(
                window_counts=report["window_counts"],
                release_count=report["release_count"],
                report_sha256=digest(report_path),
                status=report["status"],
            )
            return report_path.parent

        positive = validate("independent_holdout", holdout)
        positive_report = read(positive / "report.json")
        assert positive_report["window_counts"]["calibrated_scored"] == 4
        assert positive_report["release_count"] == 4
        assert set(positive_report["holdout_sessions"]).isdisjoint(
            row["id"] for row in frozen["training_sessions"]
        )
        assert positive_report["status"] == "compared"
        with (positive / "releases.csv").open() as f:
            observed = list(csv.DictReader(f))
        assert len(observed) == len(truth["releases"]["synthetic_holdout"])
        for row in observed:
            expected = truth["changed_axes"][row["joint"]]["delay_ms"]
            assert row["real_channel"] == row["factory_channel"] == row["calibrated_channel"] == "dq"
            assert float(row["factory_minus_real_ms"]) == -expected
            assert float(row["calibrated_minus_real_ms"]) == 0
        assert len((positive / "per_joint.csv").read_text().splitlines()) == 17
        nominal = positive_report["factory"]["aggregate"]
        calibrated = positive_report["calibrated"]["aggregate"]
        assert all(calibrated[k] < nominal[k] for k in nominal)
        results["independent_holdout"].update(
            factory_native_rmse=nominal,
            calibrated_native_rmse=calibrated,
            paired_native_samples=positive_report["calibrated"]["counts"],
            factory_minus_observed_delay_ms=[float(r["factory_minus_real_ms"]) for r in observed],
            calibrated_minus_observed_delay_ms=[float(r["calibrated_minus_real_ms"]) for r in observed],
        )
        validate("reuse_training_session", train, failure=("重复", "训练场次", "training", "overlap"))

        corrupt = dict(frozen, parameters=dict(frozen["parameters"]))
        corrupt["parameters"]["FL_foot_joint"] = dict(corrupt["parameters"]["FL_foot_joint"], delay_ms=6)
        tampered = scratch / "modified_profile.json"
        dump(tampered, corrupt)
        validate("modified_frozen_fit", holdout, tampered, failure=("指纹", "校验", "integrity", "digest"))

        # Repack all source shards without altering a single uncompressed packet.
        replica = scratch / "repacked_training"
        copy_raw(train, replica, "changed-name-and-host-identity")
        for shard in (replica / "raw").glob("*.gz"):
            original = train / "raw" / shard.name
            payload = gzip.decompress(original.read_bytes())
            shard.write_bytes(gzip.compress(payload, compresslevel=1, mtime=1))
            assert digest(shard) != digest(original) and gzip.decompress(shard.read_bytes()) == payload
        invoke(
            "analyze_repacked",
            ["compare", replica, "--command-events", "--pre-ms", 80, "--post-ms", 134],
            True,
        )
        old_windows = {digest(p) for p in (train / "command_events/events").glob("*/window.npz")}
        new_windows = {digest(p) for p in (replica / "command_events/events").glob("*/window.npz")}
        assert old_windows.isdisjoint(new_windows)
        validate("repacked_renamed_training", replica, failure=("副本", "重复", "时间重叠", "overlap"))

        # Native processing restricted to 120 ms before the first release legitimately yields no windows.
        # This copy can therefore only be matched through source provenance, not window bytes.
        sys.path.insert(0, str(motion.parent))
        from command_analysis import analyze
        from prepare import prepare

        (replica / "command_events").rename(scratch / "full_replica_extraction")
        meta = read(replica / "session.json")
        pre_only = scratch / "pre_release_data"
        start = meta["host_mono_ns"]
        prepare(replica, pre_only, start, start + 120 * MS, journal_only=True)
        sim_python = os.environ.get(
            "P30_SIM_PYTHON", str(Path.home() / "miniconda3/envs/p30-sim2sim/bin/python")
        )
        h = meta["urdf_sha256"]
        analyze(
            replica,
            pre_only,
            replica / "command_events",
            Path(meta["urdf"]),
            h,
            h,
            sim_python,
            os.environ.copy(),
            meta["command_events"],
        )
        pre_summary = read(replica / "command_events/summary.json")
        assert pre_summary["status"] == "no_changes" and pre_summary["event_count"] == 0
        validate("repacked_without_common_windows", replica, failure=("副本", "重复", "时间重叠", "overlap"))

        # Drop real encoded simulated IMU publications bracketing release one; preserve the other epochs.
        degraded = scratch / "known_imu_gap"
        meta = copy_raw(holdout, degraded, "synthetic-injected-quality-control")
        shard = degraded / "raw/000001.jsonl.gz"
        keep = []
        removed = 0
        for line in gzip.decompress(shard.read_bytes()).splitlines(keepends=True):
            _, mono, topic, _ = json.loads(line)
            if topic == "latentos/imu" and 188 * MS <= mono - meta["host_mono_ns"] <= 220 * MS:
                removed += 1
            else:
                keep.append(line)
        assert removed == 9
        shard.write_bytes(gzip.compress(b"".join(keep), compresslevel=2, mtime=0))
        invoke("analyze_imu_gap", ["compare", degraded, "--command-events"], True)
        degraded_output = validate("injected_imu_gap", degraded)
        gaps = [json.loads(line) for line in (degraded_output / "windows.jsonl").read_text().splitlines()]
        first = next(row for row in gaps if row["event"] == "000001")
        assert first["factory_status"] == first["calibrated_status"] == "ineligible", first
        assert not any(first["unique_counts"].values())
        assert sum(row["calibrated_status"] == "scored" for row in gaps) == 3
        # Refit with identical train input and a deliberately different held-out outcome.
        # A train-only frozen artifact must reproduce byte for byte under that substitution.
        alternate = scratch / "altered-holdout-fit"
        invoke(
            "train_replay_with_changed_holdout",
            ["calibrate", "--train", train, "--validate", degraded, "--out", alternate],
            True,
        )
        assert digest(alternate / "profile.json") == before
        results["train_replay_with_changed_holdout"]["profile_sha256"] = digest(alternate / "profile.json")
        results["injected_imu_gap"].update(
            removed_encoded_imu_frames=removed, first_event_reason=first["reason"]
        )
    assert digest(profile) == before
    dump(
        result_path,
        dict(
            source_kind="synthetic",
            frozen_profile_sha256_before_and_after=before,
            known_parameters=truth["changed_axes"],
            checks=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion", type=Path, default=ROOT / "Tools/p30w_motion/motion")
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.motion.resolve(), args.profile.resolve(), args.out.resolve())
    print("Verified frozen replay and exclusions:", args.out)
