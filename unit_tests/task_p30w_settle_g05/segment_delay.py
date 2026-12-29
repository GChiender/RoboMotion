"""Counterfactual command delays in three successive windows. Preserve airborne state and queue."""

from itertools import product, permutations
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import sys
import numpy as np
from preflight import contract, World, Transfer
from delay_check import delays
from review import BASE, ROOT, rows, check, close, select, key
from measure import tl

BITS = ["".join(bits) for bits in product("01", repeat=3)]
NAMES = ("history", "braking", "coast")


def contribution(values):
    check(
        set(values) == set(BITS) and np.isfinite(list(values.values())).all(),
        "incomplete delay pattern",
    )
    changes = np.zeros(3)
    for order in permutations(range(3)):
        a = ["0"] * 3
        for k in order:
            v = values["".join(a)]
            a[k] = "1"
            changes[k] += values["".join(a)] - v
    close(changes.sum() / 6, values["111"] - values["000"], "permutation sum")
    return changes / 6


def schedule():
    a = rows(BASE / "delays/mid_nominal.csv")
    b = rows(BASE / "delays/mid_all_4ms.csv")
    check(len(a) == len(b) == 600, "short development evidence")
    return list(zip(a, b, strict=True))


def fingerprint(w):
    h = sha256()
    for x in (
        w.data.qpos,
        w.data.qvel,
        w.active,
        w.gyro,
        w.down,
        w.q_sample,
        w.dq_sample,
        w.controller.velocity,
    ):
        h.update(x.tobytes())
    h.update(str(w.tick).encode())
    return h.hexdigest()


def shift(w, late):
    # Both settings are shorter than one control tick. No previously queued
    # command should still be outstanding. The active command must carry over.
    check(not w.pending, "transition overlap")
    before = fingerprint(w)
    ticks = delays("all_4ms" if late == "1" else "nominal") / (
        1000 * w.model.opt.timestep
    )
    check(np.all(ticks == np.rint(ticks)) and max(ticks) < w.period, "shift quantum")
    w.delay = ticks.astype(int)
    w.groups = [(int(v), np.flatnonzero(w.delay == v)) for v in np.unique(w.delay)]
    check(fingerprint(w) == before, "shift reset")


def advance(w, seq, warm=0):
    n = len(seq) + warm
    b = np.empty((n * 40, 10))
    y = np.empty(n)
    origin = w.tick

    def read(m, d):
        j = w.tick - origin - 1
        b[j, :6] = d.qvel[:6]
        b[j, 6:] = d.qpos[3:7]

    w.contact_callback = read
    touches = 0
    for i in range(n):
        y[i] = contract.design.yaw(w.data)
        z = 0.0 if i < warm else seq[i - warm]
        out = w.step((0.0, 0.0, z), "stand" if i < warm else "walk")
        if max(abs(w.controller.pre)) >= 15 or max(abs(out[12:, 1])) >= 15:
            touches += 1
    w.contact_callback = None
    check(w.tick - origin == n * 40 and np.isfinite(b).all(), "short branch")
    return b, y, touches


def segments(job):
    base, delayed = job
    check(
        key(base, "case mu raw_sha") == key(delayed, "case mu raw_sha"),
        "misaligned source",
    )
    i, mu = key(base, "case mu")
    v = contract.rep.plan(contract.PLAN[int(i)])[0]
    goal = np.sign(float(base["rate"])) * np.degrees(contract.REFERENCE)
    early, fall, late = v[:-93], v[-93:-75], v[-75:]
    check(
        len(fall) == 18 and np.all(abs(fall) > 0.0) and not late.any(), "wrong window"
    )
    results = []
    for a in "01":
        w = contract.design.cd.physical(
            World(
                controller=Transfer(),
                delays_ms=delays("all_4ms" if a == "1" else "nominal"),
            ),
            float(mu),
        )
        prefix, _, s0 = advance(w, early, 65)
        entry = fingerprint(w)
        for b in "01":
            v1 = deepcopy(w)
            shift(v1, b)
            check(fingerprint(v1) == entry, "lost entry state")
            active, ang, s1 = advance(v1, fall)
            release = fingerprint(v1)
            for c in "01":
                v2 = deepcopy(v1)
                shift(v2, c)
                check(fingerprint(v2) == release, "lost release state")
                tail, late_y, s2 = advance(v2, late)
                dy = np.degrees(np.unwrap(np.r_[ang, late_y]) - ang[0])
                final = np.median(dy[-25:])
                err = final - goal
                label = a + b + c
                sig = sha256()
                for d in (prefix, active, tail):
                    sig.update(d.tobytes())
                if label in ("000", "111"):
                    source = base if label == "000" else delayed
                    check(
                        sig.hexdigest() == source["physical_sha"], "incorrect history"
                    )
                    close(err, float(source["angle_deg"]), "wrong baseline angle")
                vnorm, wnorm = [
                    np.linalg.norm(t, axis=1).max()
                    for t in np.split(tail[-1000:, :6], 2, axis=1)
                ]
                quiet = int(vnorm < 0.03 and wnorm < 0.06)
                bad = int(not quiet or v2.saturation.any() or s0 + s1 + s2 > 0)
                results.append(
                    dict(
                        case=i,
                        mu=mu,
                        bits=label,
                        active_ticks=len(fall),
                        entry=entry,
                        release=release,
                        error_deg=err,
                        angle_at_zero_deg=dy[18],
                        coast_deg=final - dy[18],
                        quiet=quiet,
                        clips=int(v2.saturation.sum()),
                        touches=s0 + s1 + s2,
                        issue=bad,
                        physical_sha=sig.hexdigest(),
                    )
                )
    return results


def gather(dataset):
    plan = select(dataset, "case mu bits", product(range(200), (0.5, 0.7, 0.9), BITS))
    paired = []
    for a, b in schedule():
        i, mu = key(a, "case mu")
        blocks = {v: plan[i, mu, v] for v in BITS}
        for v in "01":
            check(
                len({r["entry"] for k, r in blocks.items() if k[0] == v}) == 1,
                "prefix differs",
            )
            for w in "01":
                check(
                    len(
                        {r["release"] for k, r in blocks.items() if k.startswith(v + w)}
                    )
                    == 1,
                    "branch differs",
                )
        for k, r in blocks.items():
            check(int(r["active_ticks"]) == 18, "window")
            check(
                int(r["issue"])
                == int(
                    bool(int(r["clips"]) or int(r["touches"]) or not int(r["quiet"]))
                ),
                "branch flags",
            )
        for code, s in [("000", a), ("111", b)]:
            check(s["physical_sha"] == blocks[code]["physical_sha"], "missing endpoint")
        e = {k: float(r["error_deg"]) for k, r in blocks.items()}
        changes = contribution(e)
        paired.append(
            dict(
                case=i,
                mu=mu,
                history=a["history"],
                gap=a["gap"],
                n=a["n"],
                rate=a["rate"],
                full=e["111"] - e["000"],
                prefix_only=e["100"] - e["000"],
                active_only=e["010"] - e["000"],
                coast_only=e["001"] - e["000"],
                **{"part_" + name: x for name, x in zip(NAMES, changes)},
                largest=NAMES[int(abs(changes).argmax())],
            )
        )
    return paired


def run(dest, workers):
    dest.mkdir(exist_ok=False, parents=True)
    data = []
    with ProcessPoolExecutor(workers) as p:
        for i, r in enumerate(p.map(segments, schedule()), 1):
            data.extend(r)
            if i % 100 == 0:
                print(i, len(data), flush=True)
    tl.table(dest / "measurements.csv", data)
    pairs = gather(data)
    tl.table(dest / "contrasts.csv", pairs)
    print(
        "finished", len(data), sum(int(r["issue"]) for r in data), "flags", flush=True
    )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
