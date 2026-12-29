"""Resumable deterministic local MuJoCo runs. No held-out PPO task, policy or device API."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse, json
from guard_review import cases, ident, verify
from heading_drivers import reasons
from last_window import simulate, OPTIONS
from measure import tl
from review import check, rows, BASE, ROOT

STAGES = ("dev", "stress", "new", "extra", "short", "focus")
CHUNK = 180


def schedule(tag):
    if tag not in STAGES:
        raise ValueError(tag)
    return cases([tag])


def recipe(stage, variant):
    inputs = schedule(stage)
    files = (
        ROOT / n
        for n in (
            "full_imu.py",
            "last_window.py",
            "govern.py",
            "rate_preview.py",
            "servo_preview.py",
            "rest_damping.py",
            "settled_spin.py",
            "imu_quadrature.py",
            "heading_total.py",
            "angle_control.py",
            "net_stop.py",
        )
    )
    return {
        "stage": stage,
        "version": variant,
        "size": len(inputs),
        "chunk": CHUNK,
        "cases_sha": sha256(repr(inputs).encode()).hexdigest(),
        "sources": {f.name: sha256(f.read_bytes()).hexdigest() for f in files},
    }


def reservation(path, stage, variant, resume):
    if not resume:
        path.mkdir(exist_ok=False)
    card = path / "selection.json"
    table = recipe(stage, variant)
    if not resume:
        tl.dump(card, table)
    else:
        check(
            card.is_file() and json.loads(card.read_text()) == table,
            "inconsistent resume",
        )
    return path


def validate(a, expected, variant):
    check(
        len(a) == len(expected) == len(set(expected))
        and all(r["version"] == variant for r in a)
        and {ident(r) for r in a} == set(expected),
        "changed batch",
    )
    for r in a:
        reasons(r)


def run(path, stage, variant, workers, resume=False):
    inputs = schedule(stage)
    reservation(path, stage, variant, resume)
    with ProcessPoolExecutor(workers) as pool:
        for i in range(0, len(inputs), CHUNK):
            keys = inputs[i : i + CHUNK]
            file = path / f"data_{i:06d}.csv"
            if not file.exists():
                result = list(pool.map(simulate, [(variant, g, k) for g, k in keys]))
                tmp = file.with_suffix(".part")
                tl.table(tmp, sorted(result, key=lambda r: -len(r)))
                validate(rows(tmp), keys, variant)
                check(not file.exists(), "existing chunk")
                tmp.rename(file)
            a = rows(file)
            validate(a, keys, variant)
            failed = sum(int(r["failed"]) for r in a)
            print(
                stage,
                i,
                len(a),
                failed,
                *(
                    round(max((abs(float(r[f])) for r in a if r.get(f)), default=-1), 6)
                    for f in [
                        "short_error",
                        "error",
                        "cycle_wz",
                        "cycle_psi_dot",
                        "final_peak",
                        "max_xy",
                    ]
                ),
                flush=True,
            )
    status = verify(path, [stage], variant)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("directory", type=Path)
    p.add_argument("--version", choices=tuple(OPTIONS), default="local")
    p.add_argument("--workers", type=int, default=8, choices=range(1, 33))
    p.add_argument("--resume", action="store_true")
    z = p.parse_args()
    status = run(z.directory, z.stage, z.version, z.workers, z.resume)
    raise SystemExit(1 if status["failed"] else 0)
