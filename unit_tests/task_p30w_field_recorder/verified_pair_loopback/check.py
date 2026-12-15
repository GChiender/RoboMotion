"""Run three disjoint synthetic loopback recordings through the field entry, including a fitted pair."""
import argparse
import csv
import gzip
import hashlib
import json
import signal
import socket
import subprocess
import time
from pathlib import Path

import zenoh


BASE = Path(__file__).resolve().parent
ORACLE = BASE.parents[1] / "task_p30w_cross_calibration" / "fixtures"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def capture(entry, root, paths, name, profile=None):
    session = root / name
    packets = []
    for source in paths:
        with gzip.open(source, "rt") as reader:
            packets.extend((mono, topic, bytes.fromhex(payload)) for _, mono, topic, payload in map(json.loads, reader))
    with socket.socket() as temporary:
        temporary.bind(("127.0.0.1", 0))
        port = temporary.getsockname()[1]
    endpoint = f"127.0.0.1:{port}"
    options = dict(mode="router", listen=dict(endpoints=["tcp/" + endpoint]),
                   scouting=dict(multicast=dict(enabled=False), gossip=dict(enabled=False)),
                   transport=dict(shared_memory=dict(enabled=False)))
    argv = [str(entry), "record", str(session), "--endpoint", endpoint, "--pre-ms", "100",
            "--post-ms", "154", "--group-ms", "30"]
    if profile:
        argv += ["--profile", str(profile)]
    with zenoh.open(zenoh.Config.from_json5(json.dumps(options))) as relay, (root / (name + ".log")).open("w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                events = session / "events.jsonl"
                if events.is_file() and '"transport_up"' in events.read_text():
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited before session opened, see {log.name}")
                time.sleep(0.02)
            else:
                raise RuntimeError("subscription timed out")
            start = time.monotonic_ns() + 100_000_000
            for mono, topic, payload in packets:
                delay = (start + mono - packets[0][0] - time.monotonic_ns()) / 1e9
                if delay > 0:
                    time.sleep(delay)
                relay.put(topic, payload)
            time.sleep(0.035)
            proc.send_signal(signal.SIGINT)
            status = proc.wait(timeout=240)
            if status:
                raise RuntimeError(f"{name} exited {status}, see {log.name}")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=240)
    assert load(session / "session.json")["source_kind"] == "external"
    assert load(session / "capture.json")["reason"] == "SIGINT"
    return session


def main(entry, root):
    root.mkdir(parents=True, exist_ok=False)
    train_raw = sorted((ORACLE / "synthetic_train/raw").glob("*.gz"))
    other_raw = sorted((ORACLE / "synthetic_holdout/raw").glob("*.gz"))
    assert len(train_raw) == len(other_raw) == 4
    train = capture(entry, root, train_raw, "synthetic-train")
    selection = capture(entry, root, other_raw[:2], "synthetic-validation")
    fit = root / "fit"
    with (root / "calibrate.log").open("w") as log:
        subprocess.run([str(entry), "calibrate", "--train", str(train), "--validate", str(selection),
                        "--out", str(fit)], stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
    frozen = fit / "profiles.json"
    pair = load(frozen)
    injected = load(ORACLE / "truth.json")["changed_axes"]
    expected = set(injected)
    for side in ("legacy", "refined"):
        assert pair[side]["source_kind"] == "external" and pair[side]["device"] == "external-unverified"
        assert {s["id"] for s in pair[side]["training_sessions"]} == {load(train/"session.json")["capture_id"]}
        assert set(pair[side]["calibrated_joints"]) == expected, pair[side]["calibrated_joints"]
        for joint, values in injected.items():
            assert pair[side]["parameters"][joint] == values, (side, joint, pair[side]["parameters"][joint])
    test = capture(entry, root, other_raw[2:], "synthetic-fresh-with-frozen-pair", frozen)
    report = test / "calibration"
    assert (test/"frozen-input.json").read_bytes() == (report/"profiles.json").read_bytes() == frozen.read_bytes()
    assert digest(frozen) == load(test/"session.json")["frozen_input_sha256"]
    checks = []
    for path in (report, report/"refined"):
        result = load(path/"report.json")
        assert result["status"] == "compared" and result["window_counts"]["calibrated_scored"] == 2
        assert result["release_count"] == 2 and result["source_kind"] == "external"
        assert result["holdout_sessions"] == [load(test/"session.json")["capture_id"]]
        assert len(result["training_sessions"]) == 1
        checks.append(result["window_counts"])
    with (report/"现场边沿.csv").open(encoding="utf-8-sig") as reader:
        edges = list(csv.DictReader(reader))
    assert len(edges) == 2 and all(row["common"] == "1" for row in edges), edges
    assert {r["joint"] for r in edges} == expected
    for row in edges:
        # The oracle feeds back the step on its next 2 ms state sample.
        predicted = injected[row["joint"]]["delay_ms"] + 2
        assert float(row["factory_delay_ms"]) == 2
        assert all(float(row[model + "_delay_ms"]) == predicted for model in ("real", "legacy", "refined"))
    with (report/"现场逐轴.csv").open(encoding="utf-8-sig") as reader:
        assert len(list(csv.DictReader(reader))) == 16
    train_info = pair["legacy"]["training_sessions"][0]
    selection_info = load(fit/"split.json")["validation"][0]
    test_info = load(report/"split.json")["validation"][0]
    for kind in ("board_range", "host_mono_range", "host_unix_range"):
        assert train_info[kind][1] < selection_info[kind][0] <= selection_info[kind][1] < test_info[kind][0]
    summary = dict(origin="synthetic MuJoCo oracle publications, Zenoh external_loopback only",
                   inputs=[dict(subset=["all four training episodes","first two holdout episodes","last two holdout episodes"][i],
                                session_id=s["id"], board_range=s["board_range"], host_mono_range=s["host_mono_range"])
                           for i, s in enumerate((train_info, selection_info, test_info))],
                   entry=str(entry), entry_sha256=digest(entry), field_report_sha256=digest(entry.with_name("field_report.py")),
                   profile_bundle_sha256=digest(frozen), algorithms=checks,
                   parameters={k:{j:pair[k]["parameters"][j] for j in sorted(expected)} for k in ("legacy","refined")},
                   observed=[{k:r[k] for k in ("joint","real_delay_ms","factory_delay_ms","legacy_delay_ms",
                                               "refined_delay_ms","common")} for r in edges])
    (root/"result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.entry.resolve(), args.out.resolve())
