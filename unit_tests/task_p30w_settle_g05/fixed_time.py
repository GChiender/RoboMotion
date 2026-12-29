"""Compare the same timed drive, unchanged terminal walk, at 0.5 ms physics resolution."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import sys
import numpy as np

from review import check, close, key, rows, select, ROOT, BASE, load_trace
from measure import sim, tl
from historical import rep, Transfer
from heading_total import Braked

ID = "mu rate shape"


def clean(array):
    x = np.asarray(array)
    check(
        np.all(np.abs(x) <= np.nextafter(1.3, np.inf)),
        "not an endpoint rounding difference",
    )
    return np.clip(x, -1.3, 1.3)


def cases():
    return list(
        product(
            [0.5, 0.7, 0.9], [-1.3, 1.3, -0.36, 0.36, -0.18, 0.18], ["direct", "smooth"]
        )
    )


def path(dest, label, k):
    return dest / (label + "_" + "_".join(map(str, k)) + ".npz")


def inspect(label, k, d):
    mu, v, shape = k
    raw = rep.synthetic(v, shape)
    request = raw if label == "original" else clean(raw)
    ref = request if label == "original" else np.clip(request, -0.8, 0.8)
    n = len(request)
    check(n in (575, 593) and not raw[-75:].any() and raw[-76] != 0, "timed drive")
    close(np.sum(raw), 500 * v, "area")
    check(np.array_equal(d["request"], request), "raw changed")
    close(d["reference"], ref, "reference")
    last = np.r_[0.0, d["accepted"][:-1]]
    close(d["accepted"], last + np.clip(ref - last, -0.1, 0.1), "drive slew")
    check(
        all(np.isfinite(x).all() for x in d.values())
        and d["body"].shape == (40 * n, 10)
        and d["normal"].shape == (40 * n, 4),
        "physical steps",
    )
    check((d["normal"] >= 0).all(), "negative normal")
    y = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    end = np.median(y[-25:])
    b = d["body"][-1000:]
    quiet = int(
        max(np.linalg.norm(b[:, :3], axis=1)) < 0.03
        and max(np.linalg.norm(b[:, 3:6], axis=1)) < 0.06
    )
    metrics = sim.response(d, 0, n)
    lim = dict(
        clips=int(d["clips"].sum()),
        pre=int((abs(d["pre"]) >= 15).sum()),
        wheel=int((abs(d["mit"][:, 12:, 1]) >= 15).sum()),
    )
    req = np.degrees(np.sum(request) * 0.02)
    actual = np.degrees(np.sum(d["accepted"]) * 0.02)
    return dict(
        branch=label,
        mu=mu,
        rate=v,
        shape=shape,
        raw_sha=sha256(raw.tobytes()).hexdigest(),
        request_sha=sha256(request.tobytes()).hexdigest(),
        mit_sha=sha256(d["mit"].tobytes()).hexdigest(),
        input_changes=int((request != raw).sum()),
        phys_steps=len(d["body"]),
        requested=req,
        accepted=actual,
        final_deg=end,
        error_request=end - req,
        error_accepted=end - actual,
        peak_xy=np.linalg.norm(d["pos"][:, :2] - d["pos"][0, :2], axis=1).max(),
        control_wz=abs(d["body"][39:-1:40, 5]).max(),
        quiet=quiet,
        **lim,
        **metrics,
        failed=int(
            not quiet
            or any(lim.values())
            or max(metrics["wz"], metrics["psi_dot"]) > 1.3
        ),
    )


def one(job):
    dest, label, k = job
    mu, v, shape = k
    raw = rep.synthetic(v, shape)
    w = rep.warm(mu, [], Transfer if label == "original" else Braked)
    rec = sim.Recorder(w, len(raw))
    for x in raw if label == "original" else clean(raw):
        rec.tick(x)
    d = rec.finish()
    out = inspect(label, k, d)
    with path(dest, label, k).open("xb") as f:
        np.savez_compressed(f, **d)
    return out


def audit(dest=BASE / "sustained"):
    earlier = select(rows(BASE / "chains/stress.csv"), ID, cases())
    parts = rows(dest / "sustained.csv")
    arms = ("original", "bounded")
    reg = select(parts, "branch " + ID, [(v, *k) for v, k in product(arms, cases())])
    out = {}
    for variant in arms:
        for k in cases():
            sk = tuple(map(str, k))
            data = load_trace(path(dest, variant, k))
            ref = reg[(variant, *sk)]
            actual = inspect(variant, k, data)
            check(
                {n: str(v) for n, v in actual.items()} == ref,
                "changed fixed time replay",
            )
            if variant == "original":
                close(
                    float(earlier[sk]["peak_control_wz"]),
                    actual["control_wz"],
                    "old control peak",
                )
                close(
                    float(earlier[sk]["peak_xy_m"]), actual["peak_xy"], "old position"
                )
        group = [r for r in parts if r["branch"] == variant]
        out[variant] = dict(
            failed=sum(int(r["failed"]) for r in group),
            steps=sum(int(r["phys_steps"]) for r in group),
            count=len(group),
            quiet=sum(int(r["quiet"]) for r in group),
            wheel=sum(int(r["wheel"]) + int(r["pre"]) for r in group),
            clips=sum(int(r["clips"]) for r in group),
            peak={
                f: max(float(r[f]) for r in group)
                for f in ["wz", "psi_dot", "rl_n", "rl_20n", "all_n", "peak_xy"]
            },
            by_amplitude={
                str(rate): {
                    f: max(
                        abs(float(r[f])) for r in group if abs(float(r["rate"])) == rate
                    )
                    for f in [
                        "wz",
                        "psi_dot",
                        "error_request",
                        "error_accepted",
                        "accepted",
                        "final_deg",
                    ]
                }
                for rate in [0.18, 0.36, 1.3]
            },
        )
    return out, parts


def run(dest, n):
    dest.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(n) as pool:
        table = list(pool.map(one, product([dest], ["original", "bounded"], cases())))
    tl.table(dest / "sustained.csv", table)
    for label in ("original", "bounded"):
        print(label, sum(v["failed"] for v in table if v["branch"] == label))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(audit()[0])
    else:
        run(ROOT / sys.argv[1], int(sys.argv[2]))
