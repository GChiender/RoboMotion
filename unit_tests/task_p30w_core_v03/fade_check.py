"""Repeat frozen simulation checks on the long-fade branch. No training."""

from pathlib import Path
import sys

from core_v03 import fade
from validation import HERE
import recheck

LOW = HERE / "development/slow06"
ROOT = HERE / "development/brake06"
CODE = Path(fade.__file__).parent


def config():
    m = recheck.private("final_check")
    m.phase_feedback = fade
    m.LOW = LOW
    m.ROOT = ROOT
    m.CODE = CODE
    m.COMMON = [
        CODE / "__init__.py",
        CODE / "__main__.py",
        CODE / "sim",
        Path(__file__).resolve(),
        HERE / "test_fade.py",
        HERE / "渐退时钟验证.md",
        HERE / "final_check.py",
        HERE / "settle_check.py",
    ]
    return m


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name not in {
            "seal",
            "pairs",
            "grid",
            "pauses",
            "changes",
            "speeds",
            "spins",
            "rooms",
            "flat",
        }:
            raise ValueError(name)
        config().run(name)
