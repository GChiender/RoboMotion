"""Replay existing command records into temporary files on their original filesystem."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

import test_runner


def distribution(ns):
    ordered = sorted(ns)
    return {
        "samples": len(ns),
        "median_ms": round(statistics.median(ns) / 1e6, 4),
        "p99_ms": round(ordered[math.ceil(.99 * len(ns)) - 1] / 1e6, 4),
        "max_ms": round(max(ns) / 1e6, 4),
        "over_50ms": sum(n > 50_000_000 for n in ns),
    }


def main(log):
    app = test_runner.load()
    body = log.read_bytes()
    groups, group = [], []
    for line in body.splitlines():
        row = json.loads(line)
        group.append(row)
        if row["event"] in ("sent", "send_error"):
            groups.append(group)
            group = []
        if row["event"] == "send_error":
            break
    capture_root = log.parents[3]
    measures = {key: {"row": [], "control_tick_group": [], "close": []} for key in ("per_row_fsync", "unbuffered_then_fsync_at_seal")}
    with tempfile.TemporaryDirectory(prefix=".offline-journal-benchmark-", dir=capture_root) as tmp:
        same_filesystem = os.stat(tmp).st_dev == log.stat().st_dev
        assert same_filesystem
        for repetition in range(7):
            for name in (list(measures) if repetition % 2 == 0 else reversed(measures)):
                p = Path(tmp) / f"{repetition}-{name}.jsonl"
                if name == "per_row_fsync":
                    writer = contextlib.nullcontext(lambda row: app.CLIPS.TOOLS["append"](p, row))
                else:
                    writer = app.command_journal(p)
                metrics = measures[name]
                with writer as append:
                    for rows in groups:
                        tick = time.perf_counter_ns()
                        for row in rows:
                            start = time.perf_counter_ns()
                            append(row)
                            metrics["row"].append(time.perf_counter_ns() - start)
                        metrics["control_tick_group"].append(time.perf_counter_ns() - tick)
                    seal = time.perf_counter_ns()
                metrics["close"].append(time.perf_counter_ns() - seal)
                assert [json.loads(l) for l in p.read_bytes().splitlines()] == [r for g in groups for r in g]
    return {
        "operation": "offline file writes only, no transport",
        "start_unix_ns": run_start,
        "source_journal": str(log),
        "sha256": hashlib.sha256(body).hexdigest(),
        "repetitions_each": 7,
        "original_tick_groups": len(groups),
        "original_rows": sum(map(len, groups)),
        "same_capture_filesystem": same_filesystem,
        "all_readbacks_identical": True,
        "modes": {name: {k: distribution(v) for k, v in metrics.items()} for name, metrics in measures.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commands", type=Path)
    run_start = time.time_ns()
    print(json.dumps(main(parser.parse_args().commands), indent=2))
