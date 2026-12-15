"""Independent audit of the grid's 20 ms records. No simulator imports or hardware I/O."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

BASE = Path(__file__).resolve().parent
GRID = {
    f"v{i}_{side}{j}": (i / 100, sign * j / 100)
    for i in range(10, 101, 10)
    for j in range(10, 71, 10)
    for side, sign in (("L", 1), ("R", -1))
}


def circle(xy):
    """Seed with one circumcircle and fit all three parameters directly."""
    origin = xy[len(xy) // 2]
    data = xy - origin
    chords = data[[0, -1]]
    if np.linalg.matrix_rank(chords) < 2:
        raise ValueError("degenerate arc")
    center = np.linalg.solve(2 * chords, np.sum(chords**2, axis=1))

    def residual(u):
        return np.hypot(data[:, 0] - u[0], data[:, 1] - u[1]) - u[2]

    result = least_squares(
        residual,
        [*center, np.linalg.norm(center)],
        method="lm",
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
        max_nfev=1000,
    )
    if not result.success or result.x[2] <= 0:
        raise ValueError("fit")
    z = (data[:, 0] - result.x[0]) + 1j * (data[:, 1] - result.x[1])
    angle = np.angle(z[1:] * z[:-1].conj()).sum()
    return result.x[2], math.sqrt(np.mean(result.fun**2)), math.degrees(angle)


def assess(xy, yaw, direction):
    """Use incremental angles so wraparound and turn sign are checked explicitly."""
    headings = np.exp(1j * yaw)
    dyaw = np.angle(headings[1:] * headings[:-1].conj())
    distance = np.hypot(*np.diff(xy, axis=0).T)
    span = (len(xy) - 1) * 0.02
    body = math.degrees(dyaw.sum())
    radius, rms, arc = circle(xy)
    middle = len(xy) // 2
    first, second = xy[: middle + 1], xy[middle:]
    flags = []
    if span < 2:
        flags.append("short")
    if min(body * direction, arc * direction) < 50:
        flags.append("angle")
    if rms >= max(0.01, 0.05 * radius):
        flags.append("residual")

    def change(a, b, flag):
        d = 2 * abs(a - b) / (abs(a) + abs(b)) if abs(a) + abs(b) else math.inf
        if d > 0.30:
            flags.append(flag)
        return d

    speed_dr = change(distance[:middle].mean(), distance[middle:].mean(), "speed_drift")
    yaw_dr = change(dyaw[:middle].mean(), dyaw[middle:].mean(), "yaw_drift")
    radius_dr = change(circle(first)[0], circle(second)[0], "radius_drift")
    arc_dev = (
        100 * (distance.sum() / abs(dyaw.sum()) / radius - 1)
        if abs(body) > 1e-3
        else None
    )
    shift = 100 * (circle(xy[50:])[0] / radius - 1) if len(xy) >= 151 else None
    return dict(
        flags="|".join(flags) or "ok",
        fitted_m=radius,
        rms_mm=1000 * rms,
        body_deg=body,
        arc_deg=arc,
        window_s=span,
        path_speed_m_s=distance.sum() / span,
        yaw_rad_s=dyaw.sum() / span,
        speed_drift=speed_dr,
        yaw_drift=yaw_dr,
        radius_drift=radius_dr,
        start3_delta_pct=shift,
        arc_per_yaw_delta_pct=arc_dev,
    )


def inspect(path):
    name = path.stem
    v, w = GRID[name]
    data = path.read_bytes()
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["name"] == name and meta["v"] == v and meta["w"] == w, name
    assert meta["sha"] == hashlib.sha256(data).hexdigest(), name
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    rows = list(reader)
    p = {
        k: np.array([float(r[k]) for r in rows])
        for k in reader.fieldnames
        if k != "phase"
    }
    assert all(np.isfinite(x).all() for x in p.values()), name
    tick = np.arange(len(rows))
    assert np.array_equal(p["cmd_ms"], tick * 20) and np.array_equal(
        p["state_ms"], (tick + 1) * 20
    ), name
    n = len(rows) - 250
    phase = np.asarray([r["phase"] for r in rows])
    assert np.array_equal(phase, np.where(tick < n, "turn", "brake")), name
    assert n <= 3000 and n >= 300 and np.all(p["contact"] == 0), name
    assert meta["stop_cmd_ms"] == n * 20 and meta["end_ms"] == len(rows) * 20, name
    assert meta["stopped"] == bool(p["still"][-1]), name
    gap = np.minimum(100 - np.abs(p["x"] - 100), 100 - np.abs(p["y"] - 100))
    assert np.allclose(gap, p["center_gap_m"], rtol=0, atol=1e-10) and gap.min() > 0, (
        name
    )
    for axis, target, limit in (("vx", v, 0.02), ("vy", 0, 0.02), ("wz", w, 0.04)):
        request = np.where(tick < n, target, 0.0)
        expected = np.sign(target) * np.minimum(abs(target), limit * (tick + 1))
        expected[n:] = np.sign(target) * np.maximum(
            abs(target) - limit * np.arange(1, 251), 0
        )
        np.testing.assert_allclose(
            p["req_" + axis], request, rtol=0, atol=1e-12, err_msg=name
        )
        np.testing.assert_allclose(
            p["cmd_" + axis], expected, rtol=0, atol=1e-12, err_msg=name
        )
    window = slice(99, n)
    assert p["state_ms"][window][0] == 2000
    xy = np.column_stack((p["x"], p["y"]))[window]
    h = p["yaw"][window]
    progress = np.degrees(np.cumsum(np.angle(np.exp(1j * np.diff(h))))) * np.sign(w)
    # Progress[0] ends at 2020 ms. Earliest cutoff at 6000 ms is index 199.
    assert np.all(progress[199:-1] < 150) and (n == 3000 or progress[-1] >= 150), name
    assert abs(progress[-1] - np.sign(w) * meta["turn_deg"]) < 1e-8, name
    m = assess(xy, h, np.sign(w))
    if not p["still"][-1]:
        m["flags"] = "not_stopped" + ("" if m["flags"] == "ok" else "|" + m["flags"])
    nominal = v / abs(w)
    return dict(
        name=name,
        steps=len(rows),
        nominal_m=nominal,
        error_m=m["fitted_m"] - nominal,
        relative_error_pct=100 * (m["fitted_m"] - nominal) / nominal,
        **m,
        raw_sha256=hashlib.sha256(data).hexdigest(),
    )


def compare(results, summary):
    with summary.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    index = {x["name"]: x for x in rows}
    assert len(rows) == len(GRID) and set(index) == set(GRID)
    maxima = {}
    for r in results:
        name = r["name"]
        recorded = index[name]
        valid = r["flags"] == "ok"
        assert (
            recorded["valid"] == str(valid)
            and recorded["flags"] == r["flags"].split("|")[0]
        ), name
        assert recorded["sha"] == r["raw_sha256"], name
        assert (float(recorded["v"]), float(recorded["w"])) == GRID[name], name
        assert int(recorded["end_ms"]) == 20 * r["steps"], name
        assert int(recorded["n"]) == round(50 * r["window_s"]) + 1, name
        assert abs(float(recorded["speed_m_s"]) - r["path_speed_m_s"]) < 1e-10, name
        assert abs(float(recorded["yaw_rate_rad_s"]) - r["yaw_rad_s"]) < 1e-10, name
        tests = [("nominal_m", 1e-10), ("body_deg", 1e-7), ("window_s", 1e-9)]
        if valid:
            tests.extend(
                [
                    ("fitted_m", 1e-5),
                    ("relative_error_pct", 1e-3),
                    ("error_m", 1e-5),
                    ("arc_deg", 1e-3),
                ]
            )
            assert (
                abs(float(recorded["abs_pct"]) - abs(r["relative_error_pct"])) < 1e-3
            ), name
        else:
            assert not any(
                recorded[k]
                for k in ("fitted_m", "error_m", "relative_error_pct", "abs_pct")
            ), name
        for k, tol in tests:
            err = abs(float(recorded[k]) - r[k])
            maxima[k] = max(err, maxima.get(k, 0))
            assert err < tol, (name, k, err)
    print("independent maximum discrepancies", maxima)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=Path, default=BASE.parent / "run")
    cli.add_argument("--compare", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    files = {p.stem: p for p in (args.run / "raw").glob("v*.csv")}
    assert set(files) == set(GRID), sorted(set(files) ^ set(GRID))
    results = [inspect(files[k]) for k in GRID]
    ok = [r for r in results if r["flags"] == "ok"]
    print(
        "traces",
        len(results),
        "steps",
        sum(r["steps"] for r in results),
        "passing",
        len(ok),
    )
    print("flagged", [(r["name"], r["flags"]) for r in results if r["flags"] != "ok"])
    for key in (
        "start3_delta_pct",
        "arc_per_yaw_delta_pct",
        "speed_drift",
        "yaw_drift",
        "radius_drift",
    ):
        print(key, max((abs(r[key]), r["name"]) for r in ok if r[key] is not None))
    if args.compare:
        compare(results, args.run / "fitted.csv")
    if args.out:
        with args.out.open("x", newline="") as f:
            table = csv.DictWriter(f, fieldnames=results[0])
            table.writeheader()
            table.writerows(results)


if __name__ == "__main__":
    main()
