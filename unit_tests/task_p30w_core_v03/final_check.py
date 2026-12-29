"""Strict offline V0.3.4 checks, using frozen cases. No training or hardware."""

from pathlib import Path
import sys

from core_v03 import phase_feedback
from validation import HERE, digest, need, read, save, utc, write
import decelerate
import recheck
import slow_check

LOW = HERE / "development/slow02"
ROOT = HERE / "development/brake02"
PARENT = HERE / "development/brake01"
CODE = Path(phase_feedback.__file__).parent
COMMON = [
    CODE / "__init__.py",
    CODE / "__main__.py",
    CODE / "sim",
    Path(__file__).resolve(),
    HERE / "test_phase_feedback.py",
    HERE / "单时钟验证.md",
]


def low():
    m = recheck.private("low_grid")
    m.slow_turn = phase_feedback
    m.FILES = COMMON + [
        HERE / f for f in ("low_grid.py", "rhythm.py", "slow_check.py", "test_low.py")
    ]
    return m


def high():
    decelerate.check(PARENT)
    m = recheck.private("decelerate")
    m.braking = phase_feedback
    orig = m.files
    m.CODE = CODE
    m.files = lambda: orig() + COMMON[3:]
    return m


def aborted():
    need(low().identity() == read(LOW / "run.json")["source"], "changed version")
    q = recheck.private("slow_check")
    q.Clock = q.Controller = phase_feedback.Controller
    out = []
    dest = LOW / "aborted"
    dest.mkdir(exist_ok=False)
    for k in slow_check.tm.C:
        _, rows, trace = q.check(k)
        item = rows[-1]
        need(item["model"] == "v032", "invalid entry")
        item["model"] = "v034"
        out.append(item)
        save(
            dest / (k + ".npz"),
            {
                key.replace("v032", "v034"): val
                for key, val in trace.items()
                if not key.startswith(("v02", "v031"))
            },
        )
    write(dest / "scores.json", out)
    write(
        dest / "index.json",
        dict(
            utc=utc(),
            count=len(out),
            accepted_trials=0,
            training_samples=0,
            files={p.name: digest(p) for p in dest.iterdir()},
        ),
    )


def run(mode):
    if mode == "grid":
        low().run(LOW)
    elif mode == "C":
        aborted()
    elif mode == "verify":
        high().check(ROOT)
        low().inspect(low().verify(LOW))
    elif mode == "seal":
        high().mark(ROOT)
    elif mode == "rooms":
        high().runner(ROOT).rooms_check()
    elif mode == "flat":
        high().runner(ROOT).compatibility()
    elif mode in ("pairs", "pauses", "spins", "speeds", "changes"):
        high().batch(ROOT, mode)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        run(mode)
