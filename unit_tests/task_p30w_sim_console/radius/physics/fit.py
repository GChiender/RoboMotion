"""XY least squares and independently generated fit flags from saved raw steps."""

from pathlib import Path
import csv, json, hashlib, math, sys
import numpy as np

ROOT = Path(__file__).resolve().parent


def fit(z):
    m = z.mean(0)
    y = z - m
    x = np.c_[2 * y, np.ones(len(z))]
    center = np.linalg.lstsq(x, (y * y).sum(1), rcond=None)[0][:2]
    for _ in range(50):
        vec = center - y
        d = np.linalg.norm(vec, axis=1)
        dev = d - d.mean()
        u = vec / d[:, None]
        delta = np.linalg.lstsq(u - u.mean(0), -dev, rcond=None)[0]
        center += delta
        if np.linalg.norm(delta) < 1e-10:
            break
    else:
        raise ValueError("fit not converged")
    vec = y - center
    d = np.linalg.norm(vec, axis=1)
    heading = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
    return d.mean(), d.std(), math.degrees(heading[-1] - heading[0]), *(center + m)


def judge(path, row):
    raw = path / (row["name"] + ".csv")
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == row["sha"]
    a = np.genfromtxt(raw, delimiter=",", names=True, dtype=None, encoding="utf-8")
    assert np.array_equal(a["state_ms"], 20 * np.arange(1, len(a) + 1)) and np.all(
        a["cmd_vy"] == 0
    )
    d = a[(a["phase"] == "turn") & (a["state_ms"] >= 2000)]
    v, w = row["v"], row["w"]
    assert np.allclose(d["cmd_vx"], v) and np.allclose(d["cmd_wz"], w)
    xy = np.c_[d["x"], d["y"]]
    t = d["state_ms"] * 0.001
    yaw = np.unwrap(d["yaw"])

    def interval(i, j):
        dt = t[j] - t[i]
        return (
            np.linalg.norm(np.diff(xy[i : j + 1], axis=0), axis=1).sum() / dt,
            (yaw[j] - yaw[i]) / dt,
            fit(xy[i : j + 1])[0],
        )

    span = t[-1] - t[0]
    radius, rms, angle, cx, cy = fit(xy)
    arc = math.degrees(yaw[-1] - yaw[0])
    mid = len(t) // 2
    start = np.array(interval(0, mid))
    end = np.array(interval(mid, len(t) - 1))
    speed, omega, _ = interval(0, len(t) - 1)
    changes = abs(end - start) * 2 / (abs(start) + abs(end))
    flags = []
    if row["collision_ms"]:
        flags.append("contact")
    if not row["stopped"]:
        flags.append("not_stopped")
    if span < 2:
        flags.append("short")
    if min(arc * np.sign(w), angle * np.sign(w)) < 50:
        flags.append("angle")
    if rms >= max(0.01, 0.05 * radius):
        flags.append("residual")
    for label, k in zip(("speed_drift", "yaw_drift", "radius_drift"), changes):
        if k > 0.30:
            flags.append(label)
    return dict(
        **row,
        window_s=span,
        speed_m_s=speed,
        yaw_rate_rad_s=omega,
        body_deg=arc,
        arc_deg=angle,
        fitted_m=radius,
        rmse_mm=rms * 1000,
        center_x=cx,
        center_y=cy,
        relative_error_pct=100 * (radius / row["nominal_m"] - 1),
        speed_change=changes[0],
        yaw_change=changes[1],
        radius_change=changes[2],
        flags="|".join(flags) or "ok",
    )


def main():
    q = ROOT / sys.argv[1]
    data = json.loads((q / "trials.json").read_text())
    report = [judge(q, r) for r in data]
    with (q / "fitted.csv").open("x") as f:
        table = csv.DictWriter(f, fieldnames=report[0])
        table.writeheader()
        table.writerows(report)
    for r in report:
        print(
            r["name"],
            *[
                "%.4f" % r[k]
                for k in ("nominal_m", "fitted_m", "rmse_mm", "body_deg", "arc_deg")
            ],
            r["flags"],
        )


if __name__ == "__main__":
    main()
