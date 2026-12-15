"""Offline index of native SE2 arbitration requests. No SDK or device access."""

import csv
import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "Tools/p30w_motion"))
from s2r_transfer.sessions import (  # noqa: E402
    BASE,
    DEVICE,
    SHA,
    URDF,
    decode,
    require,
    sha,
)

ROOT = BASE / "P30W_运动采集"
TOPIC = "latentos/mc/se2_velocity_command"
COLS = ["path", "sha256", "lines", "commands"]
dtype = np.dtype(
    [("file", "i4"), ("line", "i4"), ("host", "i8"), ("board", "i8"), ("v", "f8", 3)]
)


def read(path):
    digest = sha(path)
    needle = TOPIC.encode()
    data = []
    n = 0
    with gzip.open(path, "rb") as stream:
        for n, raw in enumerate(stream, 1):
            if needle not in raw:
                continue
            _, host, topic, wire = json.loads(raw)
            require(topic == TOPIC, "topic")
            t, v = decode("cmd", bytes.fromhex(wire))
            require(all(map(math.isfinite, v)), "finite command")
            data.append((int(path.name.split(".")[0]), n, host, t, v))
    return (str(path), digest, n, len(data)), np.asarray(data, dtype=dtype)


def scan():
    require(sha(URDF) == SHA, "URDF")
    paths = sorted(ROOT.glob("*/raw"))
    payload = {}
    with (
        ProcessPoolExecutor(max_workers=6) as pool,
        (OUT / "shards.csv").open("w", encoding="utf-8", newline="") as f,
    ):
        table = csv.writer(f)
        table.writerow(COLS)
        for directory in paths:
            meta = json.loads((directory.parent / "session.json").read_bytes())
            require(
                meta["source_kind"] == "real"
                and meta["device"] == DEVICE
                and meta["urdf_sha256"] == SHA,
                "identity",
            )
            files = sorted(directory.glob("*.jsonl.gz"))
            require(
                [p.name for p in files]
                == [f"{i:06d}.jsonl.gz" for i in range(1, len(files) + 1)],
                "missing shards",
            )
            partial = sorted(directory.glob("*.jsonl.gz.partial"))
            require(
                not partial
                or [x.name for x in partial]
                == [f"{len(files) + 1:06d}.jsonl.gz.partial"],
                "extra partial",
            )
            files += partial
            arrays = []
            for row, a in pool.map(read, files):
                table.writerow(row)
                arrays.append(a)
            merged = np.concatenate(arrays) if arrays else np.zeros(0, dtype=dtype)
            recorded = json.loads((directory.parent / "capture.json").read_bytes())[
                "frames"
            ][TOPIC]
            require(recorded == len(merged), "command count mismatch")
            payload[directory.parent.name] = merged
            print(
                directory.parent.name,
                len(files),
                len(merged),
                int(np.any(merged["v"] != 0, axis=1).sum()),
                flush=True,
            )
    np.savez_compressed(OUT / "arbitration.npz", **payload)


if __name__ == "__main__":
    scan()
