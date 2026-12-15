"""Confirm policy bytes, repeatability and equal-time sensitivity for the largest gap."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from p30w_console.sim import D

HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import policy_input

    spec = importlib.util.spec_from_file_location(
        "arc_fit", HERE.parent / "task_p30w_sim_console/radius/physics/fit.py"
    )
    fit_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit_module)
    fit = fit_module.fit

    a, b = (HERE / i for i in ("run", "repeat"))
    assert D.Environment is not None
    originals = {k: digest(policy_input.DEFAULT / k) for k in policy_input.HASHES}
    assert originals == policy_input.HASHES
    print("Policy files checked", originals)
    meta = json.loads((a / "plan.json").read_bytes())
    assert meta["script_sha"] == digest(HERE / "sweep.py")
    assert all(digest(Path(k)) == v for k, v in meta["files"].items())
    print("Loaded source files", len(meta["files"]), "MuJoCo", meta["mujoco"])
    r = json.loads((a / "results.json").read_text())
    for f in ("results.json", "trials.json", "fitted.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes()
    assert len(r) == 140 and all(y["stopped"] and not y["collision_ms"] for y in r)
    for y in r:
        p = Path("raw") / (y["name"] + ".csv")
        assert digest(a / p) == digest(b / p) == y["sha"]
    print(
        "Identical CSV hashes and results for 140 trials × 2,",
        sum(t["end_ms"] // 20 for t in r),
        "steps per set",
    )
    left, h = max(
        ((left, h) for left, h in zip(r[::2], r[1::2]) if left["valid"] and h["valid"]),
        key=lambda t: abs(t[0]["fitted_m"] - t[1]["fitted_m"]),
    )
    assert left["name"] == "v100_L20" and h["name"] == "v100_R20"
    cut = min(left["stop_cmd_ms"], h["stop_cmd_ms"])
    for y in (left, h):
        z = np.loadtxt(
            a / "raw" / (y["name"] + ".csv"),
            delimiter=",",
            skiprows=1,
            usecols=(1, 9, 10, 12),
        )
        z = z[(z[:, 0] >= 2000) & (z[:, 0] <= cut)]
        radius, rms, arc, *_ = fit(z[:, 1:3])
        print(
            y["name"],
            "equal time",
            z[0, 0],
            z[-1, 0],
            "radius, RMS, arc",
            radius,
            rms,
            arc,
        )
        assert abs(radius / y["fitted_m"] - 1) < 0.02 and abs(arc) > 50


if __name__ == "__main__":
    main()
