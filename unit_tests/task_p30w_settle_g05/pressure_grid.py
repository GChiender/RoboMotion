"""Raw pressure suite, explicitly outside the angle and PPO programs."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import sys
import numpy as np
from measure import ROOT, tl, sim, straight, schedule, Contact
from pressure import RawTurn
from trials import cases


def inputs(group):
    if group in ("seam", "prior"):
        return cases("seam")
    if group == "focus":
        return cases("failure")
    if group == "early":
        return [
            ("step", mu, -1.3, n, g, 1, 150)
            for mu, g, n in product((0.9, 0.7, 0.5), (2, 3, 4, 1), range(150, 174))
        ]
    if group == "left":
        return [
            ("step", mu, 1.3, n, g, 1, 150)
            for mu, g, n in product((0.9, 0.7, 0.5), (2, 3), range(150, 174))
        ]
    if group in ("high", "low", "nominal"):
        mu = {"high": 0.9, "low": 0.5, "nominal": 0.7}[group]
        return [
            ("step", mu, -1.3, n, g, 1, 150)
            for g in range(5, 46)
            for n in range(151, 174)
        ]
    if group == "overview":
        return [
            ("step", 0.9, -1.3, 150, 2, 1, 150),
            ("smooth", 0.9, -1.3, 250, 16, 1, 250),
            ("step", 0.9, -1.3, 153, 24, 1, 150),
            ("step", 0.9, 1.3, 161, 2, 1, 150),
            ("step", 0.9, -1.3, 170, 5, 1, 150),
            ("step", 0.9, -1.3, 171, 5, 1, 150),
            ("step", 0.5, -1.3, 169, 5, 1, 150),
        ]
    raise KeyError(group)


def one(job):
    dest, group, k = job
    klass = Contact if group == "prior" else RawTurn
    sh, mu, r, n, g, s, m = k
    before = sim.Recorder

    class Trace(before):
        def __init__(self, *args):
            super().__init__(*args)
            Trace.instance = self

        def finish(self):
            d = super().finish()
            self.memory = d
            return d

    sim.Recorder = Trace
    try:
        record = dest if group == "overview" else None
        d = straight(k, klass, record)
        trace = Trace.instance
        raw = trace.memory
        a, b, _ = schedule(sh, r, n, g, s, m)
        j = len(a)
        np.testing.assert_array_equal(raw["request"], np.r_[a, b])
        prev = np.r_[0.0, raw["accepted"][:-1]]
        np.testing.assert_allclose(
            raw["accepted"],
            prev + np.clip(raw["reference"] - prev, -0.1, 0.1),
            rtol=0.0,
            atol=1.0e-12,
        )
        hits = " ".join(
            name for name, h in zip(trace.w.names, raw["clips"].sum(axis=0)) if h
        )
        state = (
            "ok"
            if d["quiet500"]
            and not (d["pre"] or d["wheel"] or d["clips"] or d["ref_change"])
            else "limit_or_stop"
        )
        f = raw["normal"][:, 2]
        step = j * 40
        x = raw["pos"][:, :2]
        gain = raw["mit"][:, :, 3:]
        return dict(
            group=group,
            controller=klass.__name__,
            status=state,
            hits=hits,
            **d,
            first_rl_n=f[:step].max(),
            first_rl_ns=f[:step].sum() * 0.0005,
            restart_480_ns=f[step : step + 960].sum() * 0.0005,
            cycle_path_m=np.linalg.norm(np.diff(x, axis=0), axis=1).sum(),
            cycle_xy_m=np.linalg.norm(x - x[0], axis=1).max(),
            end_xy_m=np.linalg.norm(x[-1] - x[j]),
            final_peak=abs(raw["mit"][:, 12:, 1]).max(),
            pre_peak=abs(raw["pre"]).max(),
            cmd_sha=sha256(raw["request"].tobytes()).hexdigest(),
            ref_sha=sha256(raw["reference"].tobytes()).hexdigest(),
            accepted_sha=sha256(raw["accepted"].tobytes()).hexdigest(),
            gain_sha=sha256(gain.tobytes()).hexdigest(),
            exceeds_rate=int(max(d["cycle_wz"], d["cycle_psi_dot"]) > 1.3),
        )
    except (KeyError, ValueError, AssertionError) as e:
        if isinstance(e, KeyError) and hasattr(Trace, "instance"):
            try:
                extra = "non-wheel contact " + str(
                    Trace.instance.w.model.geom(e.args[0]).name
                )
            except (TypeError, KeyError, IndexError):
                extra = repr(e)
        else:
            extra = repr(e)
        return dict(
            group=group,
            controller=klass.__name__,
            status=extra,
            hits="",
            shape=sh,
            mu=mu,
            r=r,
            n=n,
            pause=g,
            m=m,
        )
    finally:
        if hasattr(Trace, "instance"):
            Trace.instance.w.contact_callback = None
            Trace.instance = None
        sim.Recorder = before


def run(dest, groups, workers):
    dest.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for group in groups:
            data = []
            for i, r in enumerate(
                pool.map(one, [(dest, group, k) for k in inputs(group)]), 1
            ):
                data.append(r)
                if not i % 300:
                    print(group, i, flush=True)
            tl.table(dest / (group + ".csv"), sorted(data, key=lambda r: -len(r)))
            good = [r for r in data if r["status"] == "ok"]
            print(
                group,
                len(good),
                "/",
                len(data),
                "failures",
                set((s["status"], s["hits"]) for s in data if s["status"] != "ok"),
                "high rate",
                sum(r.get("exceeds_rate", 0) for r in data),
                *[
                    round(max(abs(r[k]) for r in good), 4)
                    for k in [
                        "cycle_rl_n",
                        "cycle_rl_20n",
                        "error",
                        "peak_xy",
                        "cycle_wz",
                    ]
                ]
                if good
                else [],
                flush=True,
            )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
