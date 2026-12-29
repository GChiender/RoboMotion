"""Delayed-queue development experiments. Preserve the 4s checks, also test 10s of zero request."""

from hashlib import sha256
from unittest.mock import patch
import numpy as np
import independent, full_imu
from rebound import Slow
from last_window import Gate
from delay_check import CONDITIONS, delayed
from guard_review import reasons
from review import check, close, finite, fingerprint
from driver_witness import rates


class Bounded(Slow):
    policy = "bound"


METHODS = {"bound": Bounded}


def run(job):
    name, label, k = job
    if name not in METHODS or label not in CONDITIONS:
        raise ValueError(job)
    with (
        patch.object(full_imu, "Braked", METHODS[name]),
        patch.object(independent, "World", delayed(independent.World, label)),
    ):
        return full_imu.motion(k, tail=500, route=Gate)


def initial(d):
    return sha256(d["mit"][: int(d["off"])].tobytes()).hexdigest()


def inspect_tail(d, target):
    i = int(d["off"])
    end = i + 500
    check(
        0 < i
        and len(d["request"]) == end
        and d["request"][i - 1] != 0
        and not d["request"][i:].any()
        and not d["reference"][i:].any(),
        "10s release",
    )
    check(
        d["body"].shape == (40 * end, 10)
        and d["normal"].shape == (40 * end, 4)
        and d["mit"].shape == (end, 16, 6),
        "witness dimensions",
    )
    check(all(np.isfinite(w).all() for w in d.values()), "invalid tail")
    check(np.min(d["normal"]) >= 0, "negative forces")
    t = 40 * i
    body = d["body"][t:, :6]
    v, w = (np.linalg.norm(body[:, n : n + 3], axis=1) for n in (0, 3))
    outside = np.flatnonzero((v >= 0.03) | (w >= 0.06))
    yaw = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))[i:]
    psi = rates(d)[t:]
    f = d["normal"][t:]
    pos = d["pos"][i:, :2]
    p = i + 200
    late = np.median(yaw[-25:])
    early = np.median(yaw[175:200])
    return dict(
        late_error=late - target,
        late_drift=late - early,
        late_still=int(max(v[-1000:]) < 0.03 and max(w[-1000:]) < 0.06),
        late_v=v[-1000:].max(),
        late_omega=w[-1000:].max(),
        window_v=v[2000:3000].max(),
        window_omega=w[2000:3000].max(),
        late_wz=np.max(abs(body[8000:, 5])),
        late_heading=np.max(abs(psi[8000:])),
        late_clips=d["clips"][p:].sum(),
        late_peak=np.max(abs(d["mit"][p:, 12:, 1])),
        late_pre=np.max(abs(d["pre"][p:])),
        late_last_ms=(outside[-1] + 1) * 0.5 if len(outside) else 0.0,
        tail_peak_rl=f[:, 2].max(),
        tail_load=f.max(),
        late_peak_rl=f[8000:, 2].max(),
        late_load=f[8000:].max(),
        tail_travel=np.abs(np.diff(yaw)).sum(),
        tail_xy_max=np.linalg.norm(pos - pos[0], axis=1).max(),
        final_mit=sha256(d["mit"].tobytes()).hexdigest(),
        initial_mit=initial(d),
    )


def late_issues(a):
    out = []
    for field in [
        "late_error",
        "late_wz",
        "late_heading",
        "late_v",
        "late_omega",
        "late_clips",
        "late_peak",
        "late_pre",
    ]:
        v = float(a[field])
        if field == "late_error":
            bad = abs(v) > 2
        elif field in ("late_wz", "late_heading"):
            bad = v > 1.3
        elif field in ("late_peak", "late_pre"):
            bad = v >= 15
        elif field == "late_v":
            bad = v >= 0.03
        elif field == "late_omega":
            bad = v >= 0.06
        else:
            bad = v != 0
        if bad:
            out.append(field)
    return out


def row(job, d, p, info):
    name, label, k = job
    early = full_imu.evaluate(k, d, p, info)
    extra = inspect_tail(d, early["target_deg"])
    result = dict(
        version=name,
        label=label,
        **early,
        **extra,
        **{
            f: getattr(p.controller, f)
            for f in (
                "bounded_bias",
                "discarded",
                "early",
                "corrections",
                "max_delta",
                "intersected",
                "active_updates",
            )
        },
    )
    result["extended_failed"] = int(early["failed"] or bool(late_issues(result)))
    return result


def simulate(job):
    return row(job, *run(job))


def problems(a):
    original = reasons(a)
    check(a["status"] == "released", "incomplete run")
    finite(a, "late_drift late_error")
    nonnegative = finite(
        a,
        "late_v late_omega window_v window_omega late_wz late_heading late_clips late_peak late_pre late_last_ms tail_peak_rl tail_load late_peak_rl late_load tail_travel tail_xy_max",
    )
    check(
        min(nonnegative) >= 0 and 0 <= float(a["late_last_ms"]) <= 10000,
        "invalid limits",
    )
    for f in ["initial_mit", "final_mit"]:
        fingerprint(a[f])
    close(
        float(a["late_error"]),
        float(a["late_drift"]) + float(a["error"]),
        "4 and 10s mismatch",
    )
    for label, v, w in [
        ("late_still", "late_v", "late_omega"),
        ("short_quiet", "window_v", "window_omega"),
    ]:
        check(
            int(a[label]) == int(float(a[v]) < 0.03 and float(a[w]) < 0.06),
            "incorrect quiet decision",
        )
    out = original + late_issues(a)
    check(a["extended_failed"] == str(int(bool(out))), "incomplete flags")
    return out
