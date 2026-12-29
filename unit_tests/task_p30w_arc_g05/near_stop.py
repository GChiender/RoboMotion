"""Isolate the low deficit region. Use recovery.py's existing gates and gain."""

from recovery import Recovery
from probe_contact import run
from trials import cases

if __name__ == "__main__":
    run(
        Recovery,
        [name + "_pole_half" for name in ("squared", "linear", "smooth")],
        [k for k in cases("seam") if k[0] == "step" and k[4] <= 5],
    )
