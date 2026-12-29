"""Replan every raw stress command by area, using exactly the existing bounded planner."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import sys
import numpy as np
from heading_total import programs, DT
from net_stop import simulate
from net_review import coherent, sections, ID
from net_final_review import read
from final_pressure_review import RAW, FRESH, source, tests
from pressure_review import combine, check_requests
from review import ROOT, BASE, rows, select, check, close, key, RAW_KEY
from measure import schedule, tl


def shape_key(r):
    return (1, float(r["mu"]), float(r["r"]), int(r["n"]), int(r["pause"]), int(r["m"]))


def project(k, r):
    sign, mu, v, n, g, m = k
    check(
        shape_key(r) == k and r["shape"] in ("smooth", "step") and r["status"] == "ok",
        "source key",
    )
    check_requests(r)
    f, b, _ = schedule(r["shape"], v, n, g, sign, m)
    check(
        f[-g - 1] != 0
        and not any(f[-g:])
        and b[0] != 0
        and not any(b[-75:])
        and b[-76] != 0,
        "zero length",
    )
    area = DT * np.array([np.sum(f), np.sum(b)])
    close(area, DT * np.array([v * n, v * m]), "different requested angle")
    return *area, int(np.count_nonzero(f)), int(np.count_nonzero(b))


def plan():
    raw = {}
    for s in (*tests, "exposed", "extra", "extension"):
        combine(raw, source(FRESH if s in ("extra", "extension") else RAW, s))
    tasks = {shape_key(r): r for r in raw.values()}
    seen = set(programs("same"))
    diff = set(tasks) - seen
    check(
        len(raw) == len(tasks) == 8431 and not seen - set(tasks) and len(diff) == 1255,
        "source mismatch",
    )
    check(not diff.intersection(programs("new")), "overlap with new queue")
    return tasks, sorted(diff)


def run(folder, n):
    data, extra = plan()
    for k in extra:
        project(k, data[k])
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(n) as pool:
        for start in range(0, len(extra), 240):
            batch = list(pool.map(simulate, extra[start : start + 240]))
            tl.table(
                folder / f"pair_{start:04d}.csv", sorted(batch, key=lambda r: -len(r))
            )
            print(
                start,
                len(batch),
                sum(r["failed"] for r in batch),
                max((abs(r["error"]) for r in batch if "error" in r), default=None),
                flush=True,
            )


def changes(pairs):
    fields = [
        "peak_xy",
        "cycle_rl_n",
        "cycle_rl_20n",
        "cycle_all_n",
        "cycle_wz",
        "cycle_psi_dot",
        "time_s",
    ]
    scores = {}
    for name in fields:
        a, b = [
            np.array([r[prefix + "_" + name] for r in pairs])
            for prefix in ("original", "planned")
        ]
        scores[name] = dict(
            before_max=a.max(),
            after_max=b.max(),
            before_mean=a.mean(),
            after_mean=b.mean(),
            decreased=int((a > b + 1.0e-7).sum()),
            increased=int((b > a + 1.0e-7).sum()),
        )
    return dict(
        count=len(pairs),
        metrics=scores,
        full=max(abs(q["heading_error"]) for q in pairs),
        first=max(abs(q["waypoint_error"]) for q in pairs),
        p95=np.quantile([abs(r["heading_error"]) for r in pairs], 0.95),
        short=max(abs(q["after_1500"]) for q in pairs),
        duration=max(q["planned_time_s"] - q["original_time_s"] for q in pairs),
    )


def audit(reg=None):
    data, extra = plan()
    if reg is None:
        reg = read(BASE / "stop", "same")
    x = [
        r for p in sorted((BASE / "bounded_pairs").glob("pair_*.csv")) for r in rows(p)
    ]
    addon = select(x, ID, extra)
    good, bad = sections(x)
    check(not bad, "new bounded failures")
    for r in good:
        coherent(r)
    check(not reg.keys() & addon.keys(), "extra case already counted")
    all_data = {**reg, **addon}
    table = []
    for k, src in sorted(data.items()):
        a, b, n, m = project(k, src)
        kk = tuple(map(str, k))
        v = all_data[kk]
        close(
            [float(v[t]) for t in ("first_goal", "last_goal")],
            np.degrees([a, b]),
            "wrong goal",
        )
        check(v["failed"] == "0" and src["exceeds_rate"] == "1", "label mix")
        d = dict(
            zip(RAW_KEY.split(), key(src, RAW_KEY), strict=True),
            supplement=int(kk in addon),
            heading_target=float(v["target_deg"]),
            waypoint_error=float(v["first_error"]),
            heading_error=float(v["error"]),
            after_1500=float(v["short_error"]),
            original_relative=float(src["error"]),
            planned_relative=float(v["relative_error"]),
            original_time_s=(n + m) * DT,
            planned_time_s=float(v["first_s"]) + float(v["active_s"]),
            gap_ms=k[4] * 20,
            prior_input=src["cmd_sha"],
            planned_input=v["request_sha"],
        )
        for t in [
            "peak_xy",
            "cycle_rl_n",
            "cycle_rl_20n",
            "cycle_all_n",
            "cycle_wz",
            "cycle_psi_dot",
        ]:
            d["original_" + t] = float(src[t])
            d["planned_" + t] = float(v["max_xy" if t == "peak_xy" else t])
        table.append(d)
    out = {"all": changes(table)}
    for shape in ("smooth", "step", "supplement"):
        out[shape] = changes(
            [
                r
                for r in table
                if (r["supplement"] if shape == "supplement" else r["shape"] == shape)
            ]
        )
    return out, table


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(audit()[0])
    else:
        run(ROOT / sys.argv[1], int(sys.argv[2]))
