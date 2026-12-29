"""Independent, deterministic checks for G05 streaming and per-channel projection. No sampling."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from functools import lru_cache
import json, sys
import numpy as np
from core_v02.controller import Controller
from core_v02.residual import Residual, Q0
from coded_source import Stream
from preflight import Overlay, Transfer, contract, World, BEFORE, frozen
from review import check, ROOT, BASE, key, rows, select, fingerprint
from measure import tl

PARAM = json.loads((BEFORE / "design.json").read_text())["proposed"]


class Window:
    """Episode tags select which complete burst is scored. The actor never gets the tag."""

    def __init__(self, c):
        self.stream = Stream(c)
        self.target = 1 if c["history"] == "none" else 2
        self.bursts = self.skipped = self.decisions = self.tail = 0
        self.previous = 0
        self.request = 0.0
        self.fault = self.ended = False

    def tick(self, level, i):
        check(not self.ended and not self.fault, "inactive stream")
        self.fault = True
        v = self.stream.push(level, i)
        if level and not self.previous:
            self.bursts += 1
        falling = self.request * v > 0 and abs(self.request) > abs(v)
        active = -1
        if falling:
            if self.bursts == self.target:
                check(
                    not level and not self.tail and self.decisions < 18, "unknown ramp"
                )
                active = self.decisions
                self.decisions += 1
            else:
                self.skipped += 1
        elif self.decisions:
            check(
                self.decisions == 18 and not level and v == 0.0, "nonzero or early tail"
            )
            self.tail += 1
        self.previous = level
        self.request = v
        self.fault = False
        return v, active

    def finish(self):
        check(not self.fault and not self.ended, "faulted or ended")
        self.fault = True
        check(
            self.stream.complete()
            and self.decisions == 18
            and self.tail == 75
            and self.bursts == self.target
            and self.skipped == 18 * (self.target - 1),
            "early end",
        )
        self.ended = True
        self.fault = False


class Observe:
    """Build features with public delayed fields only. Do not read physics or future information."""

    def __init__(self):
        self.frames = deque(maxlen=5)
        self.tick = None
        self.fault = False

    def next(self, w, command):
        check(not self.fault, "bad history")
        self.fault = True
        check(
            w.period == 40 and (self.tick is None or self.tick == w.tick),
            "observation order",
        )
        check(
            np.shape(command) == (3,)
            and not any(command[:2])
            and abs(command[2]) <= np.nextafter(contract.MID, np.inf),
            "non-spin",
        )
        check(
            w.dq_sample.shape == (16,)
            and w.q_sample.shape == (16,)
            and w.mit.shape == (16, 6),
            "unexpected joints",
        )
        prev = (
            np.zeros(16)
            if not self.frames
            else np.r_[w.mit[:12, 0] - Q0, 0.05 * w.mit[12:, 1]]
        )
        x = np.r_[
            w.gyro * 0.25,
            w.down,
            w.q_sample[:12] - Q0,
            w.dq_sample * 0.05,
            prev,
            command,
        ].astype(np.float32)
        c = w.controller
        check(
            np.isfinite([c.angle, c.offset, c.slow_angle]).all()
            and x.shape == (53,)
            and np.isfinite(x).all(),
            "bad sensor or phase",
        )
        self.frames.append(x)
        while len(self.frames) < 5:
            self.frames.append(x)
        a, b, l = np.array([c.angle, c.offset, c.slow_angle]) * np.pi * 2
        extra = np.array(
            [np.sin(a), np.sin(b), np.cos(a), np.cos(b), np.sin(l), np.cos(l)],
            np.float32,
        )
        y = np.concatenate([*self.frames, extra])
        check(y.shape == (271,) and np.isfinite(y).all(), "invalid output")
        self.tick = w.tick + w.period
        self.fault = False
        return y


class FrozenMIT(Controller):
    """Make an isolated copy of one previously computed MIT frame."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fixed = None

    def step(self, *args, **kw):
        return self.fixed.copy()


class Project(Residual, FrozenMIT):
    pass


def audit_axis(frames, bounds):
    raw = np.asarray(frames)
    check(
        raw.ndim == 3
        and raw.shape[1:] == (16, 6)
        and len(raw)
        and np.isfinite(raw).all(),
        "bad MIT history",
    )
    model = Project(bounds, enabled=True)
    lim = np.repeat(PARAM["residual_per_limb"], 4)
    lo = np.r_[bounds[:, 0], [-15.0] * 4]
    hi = np.r_[bounds[:, 1], [15.0] * 4]
    rows16 = np.arange(16)
    column = (rows16 >= 12).astype(int)
    sigma = PARAM["sigma"]
    a = np.eye(16) * sigma
    limited = counter = slew = 0
    h = sha256()
    for x in raw:
        u = x[rows16, column]
        check(np.all((lo <= u) & (u <= hi)), "outside analytic frame")
        model.fixed = x

        def step():
            return model.step(None, None, None, None, (0.0, 0.0, contract.MID))

        for i in rows16:
            for sign in [-1, 1]:
                model.delta.fill(0)
                model.request(sign * a[i])
                projected = step()
                target = x.copy()
                jump = lim[i] * np.tanh(sigma) * sign
                unclipped = u[i] + jump
                value = max(lo[i], min(unclipped, hi[i]))
                limited += int(value != unclipped)
                target[i, column[i]] = value
                check(
                    np.array_equal(projected, target) and model.pending_action is None,
                    "wrong axis, gain, cap or derivative",
                )
                h.update(projected.tobytes())
                counter += 1
            # A sign change exercises the rate projection with an interior frame.
            if lo[i] < u[i] - lim[i] and u[i] + lim[i] < hi[i]:
                model.request(-a[i])
                second = step()
                target[i, column[i]] = u[i] + (
                    (value - u[i]) - lim[i] * PARAM["slew_fraction"]
                )
                check(np.array_equal(second, target), "slew mismatch")
                slew += 1
            check(
                np.array_equal(step(), x) and not model.delta.any(),
                "residual after reset",
            )
    return dict(attempts=counter, limited=limited, slew=slew, projection=h.hexdigest())


@lru_cache(maxsize=1)
def sources():
    primary = {(r["case"], r["mu"]): r for r in rows(BASE / "preflight/mid.csv")}
    forward = {
        r["case"]: r["observation_sha"] for r in rows(BASE / "preflight/forward.csv")
    }
    return primary, forward


def verify_one(r, i, mu):
    old, fwd = sources()
    original = old[str(i), str(mu)]
    check(
        r["case"] == str(i)
        and r["mu"] == str(mu)
        and r["trace"] == original["trace_sha"],
        "wrong episode or measured arrays",
    )
    for k in ("observations", "projection"):
        fingerprint(r[k])
    fingerprint(r["stream_sha"])
    delta = 365 + 5 * int(original["gap"]) if float(original["rate"]) < 0 else 0
    check(
        int(r["signed_zeros"]) == delta
        and (r["trace"] == r["stream_sha"]) == (delta == 0),
        "differences in coded direction",
    )
    if mu == 0.7:
        check(fwd[str(i)] == r["observations"], "nominal input changed")
    check(
        int(r["ticks"]) == int(original["steps"])
        and int(r["observed"]) == 18
        and int(r["tail"]) == 75
        and int(r["prior_controlled"]) == 0
        and int(r["skipped"]) == 18 * (original["history"] != "none"),
        "wrong window",
    )
    check(
        int(r["attempts"]) == 576
        and 0 <= int(r["limited"]) <= 576
        and 0 <= int(r["slew"]) <= 288,
        "axis count",
    )


def archived_sign(c, history):
    """Recover *only* the archive's signed-zero bytes on an offline copy for hashes.
    This runs after the simulation; none of these bytes reach the actors or plant.
    """
    prior = contract.rep.plan(c)[0].astype(np.float32)
    check(
        history.shape == (65 + len(prior), 271) and history.dtype == np.float32,
        "invalid history dimension",
    )
    old = history.copy()
    count = 0
    for j in range(5):
        source = prior[np.maximum(0, np.arange(len(prior)) - 4 + j)]
        col = old[65:, 52 + 53 * j]
        check(np.array_equal(col, source), "nonzero mismatch")
        mask = np.signbit(col) != np.signbit(source)
        check(not np.any(col[mask] != 0.0), "different nonzero in signed input")
        count += int(mask.sum())
        col[mask] = source[mask]
    check(
        history[-93:-75].tobytes() == old[-93:-75].tobytes(),
        "active features not byte-exact",
    )
    return old, count


def one(job):
    i, c, mu = job
    code = contract.source(c)
    gate = Window(c)
    h = Observe()
    w = contract.design.cd.physical(World(controller=Transfer()), mu)
    w.controller = Overlay(w.joint_range, enabled=True)
    w.reset()
    ctrl = w.controller
    fields = [[], [], [], [], [], [], []]
    decisions = []
    raw = []
    prior = 0
    for t in range(len(code) + 65):
        if t < 65:
            vec = np.zeros(271, np.float32)
            cmd = contract.design.ZERO
            stage = -1
        else:
            v, stage = gate.tick(code[t - 65], t - 65)
            cmd = (0.0, 0.0, v)
            vec = h.next(w, cmd)
        if stage >= 0:
            check(stage == len(decisions), "noncontiguous active block")
            decisions.append(vec)
            prior += int(t < len(code) + 65 - 93)
            ctrl.request(np.zeros(16))
        u = w.step(cmd, "stand" if t < 65 else "walk")
        check(ctrl.pending_action is None and not ctrl.delta.any(), "nonzero action")
        if stage >= 0:
            raw.append(u.copy())
        clocks = np.array(
            [
                ctrl.angle,
                ctrl.offset,
                ctrl.slow_angle,
                ctrl.slow_mix,
                ctrl.anchor,
                ctrl.scale,
            ]
        )
        for column, v in zip(
            fields,
            (
                w.data.qpos,
                w.data.qvel,
                u,
                w.active,
                w.saturation.astype(np.int32),
                clocks,
                vec,
            ),
            strict=True,
        ):
            column.append(v.copy())
    gate.finish()
    digest = sha256()
    for v in fields[:-1]:
        digest.update(np.array(v).tobytes())
    history = np.asarray(fields[-1])
    full = digest.copy()
    full.update(history.tobytes())
    archived, diff = archived_sign(c, history)
    digest.update(archived.tobytes())
    result = dict(
        case=i,
        mu=mu,
        signed_zeros=diff,
        stream_sha=full.hexdigest(),
        ticks=len(fields[0]),
        observed=len(decisions),
        prior_controlled=prior,
        skipped=gate.skipped,
        tail=gate.tail,
        trace=digest.hexdigest(),
        observations=sha256(np.array(decisions).tobytes()).hexdigest(),
        **audit_axis(raw, w.joint_range),
    )
    verify_one({n: str(v) for n, v in result.items()}, i, mu)
    return result


def audit(path):
    data = rows(path / "input.csv")
    jobs = frozen()
    block = select(data, "case mu", [(i, mu) for i, c, mu in jobs])
    for i, c, mu in jobs:
        verify_one(block[str(i), str(mu)], i, mu)
    return dict(
        episodes=len(data),
        different_stream_digests=sum(r["stream_sha"] != r["trace"] for r in data),
        **{
            s: sum(int(r[s]) for r in data)
            for s in (
                "signed_zeros",
                "ticks",
                "observed",
                "skipped",
                "prior_controlled",
                "tail",
                "attempts",
                "slew",
                "limited",
            )
        },
    )


def run(path, workers):
    path.mkdir(parents=True, exist_ok=False)
    d = []
    with ProcessPoolExecutor(workers) as p:
        for r in p.map(one, frozen()):
            d.append(r)
            if len(d) % 100 == 0:
                print(len(d), "reconstructed", flush=True)
    tl.table(path / "input.csv", d)
    result = audit(path)
    print(result, flush=True)
    tl.dump(path / "stream.json", result)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]))
