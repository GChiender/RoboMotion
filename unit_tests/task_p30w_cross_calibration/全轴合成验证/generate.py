#!/usr/bin/python3
"""Generate closed, offline P30W wire captures, then run the installed motion compare CLI."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_fixtures import MOTION, NS, SIM, URDF, dump, packet


def write_shard(job):
    episode, destination, clocks, elapsed_base = job
    with np.load(episode, allow_pickle=False) as arrays:
        rows = {k: arrays[k] for k in arrays.files}
    with destination.open("xb") as file, gzip.GzipFile(
        fileobj=file, mode="wb", compresslevel=4, mtime=0
    ) as wire:
        for i, ms in enumerate(rows["t"].tolist()):
            elapsed = elapsed_base + int(ms) * NS
            for offset, stream in enumerate(("imu", "target", "state", "cmd")):
                if (stream == "imu" and ms % 4) or (stream == "cmd" and ms % 20):
                    continue
                receive = elapsed + offset * 1000
                wire.write(packet(stream, clocks["board_start"] + elapsed,
                                  clocks["host_mono_start"] + receive,
                                  clocks["host_unix_start"] + receive, i, rows, i))
    return episode.stem


def compare(session):
    subprocess.run([str(MOTION / "motion"), "compare", str(session), "--command-events"], check=True)


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run([SIM, "-B", str(HERE / "oracle16.py"), str(stage)], check=True)
        truth = json.loads((stage / "truth.json").read_text())
        truth["encoder_sources_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                           for f in (Path(__file__), HERE.parent / "make_fixtures.py")}
        dump(folder / "truth.json", truth)
        urdf_hash = hashlib.sha256(URDF.read_bytes()).hexdigest()
        jobs, sessions = [], []
        for split, clock in truth["clocks_ns"].items():
            session = folder / split
            sessions.append(session)
            (session / "raw").mkdir(parents=True)
            ident = "full16-v1-" + split.removeprefix("synthetic_")
            dump(session / "session.json", dict(
                event="session_start", source_kind="synthetic", device="P30W-C0-HW0D3",
                session_id=ident, boot_id="simulated-boot-" + ident, transport="offline_simulation",
                host_mono_ns=clock["host_mono_start"], host_unix_ns=clock["host_unix_start"], clocks_ns=clock,
                urdf=str(URDF), urdf_sha256=urdf_hash, command_events=dict(pre_ms=100, post_ms=154, group_ms=30),
            ))
            episodes = sorted((stage / split).glob("*.npz"))
            assert len(episodes) == 32
            for i, episode in enumerate(episodes):
                jobs.append((episode, session / "raw" / (episode.stem + ".jsonl.gz"), clock,
                             i * truth["epoch_spacing_ms"] * NS))
            end = ((len(episodes)-1) * truth["epoch_spacing_ms"] + truth["episode_duration_ms"]) * NS + 4000
            with (session / "events.jsonl").open("x") as log:
                for label, delta in (("capture_start", 0), ("capture_stop", end)):
                    log.write(json.dumps(dict(event=label, host_mono_ns=clock["host_mono_start"] + delta,
                                              host_unix_ns=clock["host_unix_start"] + delta)) + "\n")
        with ProcessPoolExecutor(max_workers=8) as pool:
            list(pool.map(write_shard, jobs))
        for session in sessions:
            dump(session / "capture.json", dict(state="stopped", closed_segments=32))
    print("Encoded both independent captures. Starting motion compare on each.", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(compare, sessions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New fixtures directory")
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    main(args.output.resolve())
