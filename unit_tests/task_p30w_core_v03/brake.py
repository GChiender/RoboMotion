"""Simulation diagnostic only. Ablate the high-rate deceleration outputs, no new training."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from core_v01.__main__ import simulate
from core_v03.controller import Q_STAND, MID
from core_v03.continuous import Controller
from signals import real, reference, summarize, PAIRS, HERE, need, digest, recording
from native import segments, rms, stored
from gate import qualify
from validation import write, save, table, read, utc
import recheck

OUT = HERE / "braking"
PROBES = ("ref", "wheels", "legs", "both")


class Probe(Controller):
    def __init__(self, variant):
        need(variant in PROBES, "unknown variant")
        self.variant = variant
        super().__init__()

    def reset(self):
        super().reset()
        self.onset = 0.0
        self.modified = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        old = self.velocity[2]
        u = super().step(omega, gravity, q, dq, command, mode)
        yaw = self.velocity[2]
        if (
            self.spin_mix != 1.0
            or self.combined
            or command[2] * old < 0
            or abs(yaw) > abs(old)
            or (yaw == old and yaw)
        ):
            self.onset = 0.0
        elif abs(yaw) < abs(old) and not self.onset and abs(old) > MID:
            self.onset = abs(old)
        if self.onset and self.variant != "ref":
            scale = abs(yaw) / self.onset
            need(0 <= scale <= 1.0, "speed ratio")
            if self.variant in ("legs", "both"):
                u[:12, 0] = Q_STAND[:12] + scale * (u[:12, 0] - Q_STAND[:12])
            if self.variant in ("wheels", "both"):
                u[12:, 1] *= scale
            self.modified += 1
        return u


def trial(job):
    variant, key = job
    d = recording(key)
    ctl = Probe(variant)
    v = simulate(
        [(PAIRS[key], "walk", u) for u in d["u"]],
        real.observed_initial(d),
        controller=ctl,
    )
    return assess(variant, key, d, v, ctl.modified)


def assess(variant, key, d, v, modified):
    g = d["board_ns"]
    prior = stored("v031", key)
    for k in ("command", "accepted", "axes", "t_ns"):
        np.testing.assert_array_equal(prior[k], v[k])
    np.testing.assert_array_equal(prior["mit"][:, :, 2:], v["mit"][:, :, 2:])
    if variant == "ref":
        for k in prior:
            np.testing.assert_array_equal(v[k], prior[k])
    score = summarize(d, v)
    issues = qualify(summarize(d, reference(key)), score)
    rows = []
    pieces = segments(d, v, variant, key)
    for part, (start, stop), end in zip(
        [p for p in pieces if p["phase"] == "after"],
        d["edges_ns"],
        (d["edges_ns"][1, 0], g[-1] + 1),
        strict=True,
    ):
        t = g.searchsorted(stop)
        z = g.searchsorted(end)
        request = d["target"][t:z, 12:, 1]
        source = d["state"][t:z, 12:, 1]
        sim = v["mit"][t:z, 12:, 1]
        feedback = v["dq"][t:z, 12:]
        zero = np.all(request == 0, axis=1)
        settled = np.flatnonzero(
            np.convolve(zero.astype(int), np.ones(3, dtype=int), "valid") == 3
        )
        t_zero = int(settled[0])
        # Signed body-rate error over the same first half second of braking.
        n = min(25, z - t)
        rows.append(
            dict(
                variant=variant,
                label=part["window"],
                ticks=int(z - t),
                first_zero_tick=t_zero,
                first_zero_ms=float((g[t + t_zero] - stop) * 1e-6),
                real_deg=part["real_deg"],
                sim_deg=part["sim_deg"],
                after_error=part["error_increment"],
                after_local_rmse=part["local_rmse_deg"],
                gyro_500ms=rms(v["velocity"][t : t + n, 5] - d["imu"][t : t + n, 5]),
                speed_hits=int((abs(sim) >= 15).sum()),
                max_target_post_zero=float(np.max(abs(sim[zero]))),
                wheel_cmd=rms(sim - request),
                wheel_fb=rms(feedback - source),
                wheel_fb_500ms=rms(feedback[:n] - source[:n]),
                wheel_cmd_500ms=rms(sim[:n] - request[:n]),
                zero_axis_hits=(abs(sim[zero]) >= 15).sum(0).tolist(),
            )
        )
    return (
        key,
        variant,
        rows,
        dict(score=score, modified=modified, issues=issues, pieces=pieces),
        v,
    )


def save_batch(folder, results):
    info = {}
    rows = []
    folder.mkdir(exist_ok=False, parents=True)
    for key, variant, cases, record, v in results:
        title = variant + "_" + key
        info[title] = record
        record["trace"] = save(folder / (title + ".npz"), v)
        rows.extend(cases)
        s = record["score"]
        print(
            title,
            "yaw / tilt / xy",
            *[round(s[m], 4) for m in ("yaw_rmse_deg", "tilt_rmse_deg", "peak_xy")],
            record["issues"],
            "after / fb / cmd / hits",
            [
                [
                    round(c[k], 3)
                    for k in ("after_error", "wheel_fb", "wheel_cmd", "speed_hits")
                ]
                for c in cases
            ],
        )
    write(folder / "pairs.json", info)
    write(folder / "rows.json", rows)
    table(folder / "减速对照.csv", rows)
    return rows


def main():
    proof = recheck.passed()
    with ProcessPoolExecutor(4) as pool:
        for key in PAIRS:
            jobs = [(stage, key) for stage in PROBES]
            save_batch(OUT / key, pool.map(trial, jobs))
    write(
        OUT / "index.json",
        dict(
            utc=utc(),
            analytic=proof,
            source=digest(Path(__file__)),
            protocol=digest(HERE / "减速对照.md"),
            files={str(p.relative_to(OUT)): digest(p) for p in OUT.glob("*/*")},
            training_samples=0,
            hardware_output=False,
        ),
    )


def verify():
    receipt = read(OUT / "index.json")
    need(
        receipt["analytic"] == recheck.passed()
        and receipt["source"] == digest(Path(__file__))
        and receipt["protocol"] == digest(HERE / "减速对照.md"),
        "analysis changed",
    )
    for name, sha in receipt["files"].items():
        need(digest(OUT / name) == sha, name)
    return len(receipt["files"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--save"]:
        main()
    else:
        print(verify())
