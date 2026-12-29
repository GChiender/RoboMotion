"""Run an isolated simulation. CLI takes body velocities in SI units."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .controller import DT, CAP, NAMES
from .world import World

ZERO = (0.0, 0.0, 0.0)
CASES = {
    "forward": (0.4, 0.0, 0.0),
    "back": (-0.4, 0.0, 0.0),
    "left": (0.0, 0.16, 0.0),
    "right": (0.0, -0.16, 0.0),
    "ccw": (0.0, 0.0, 0.36),
    "cw": (0.0, 0.0, -0.36),
    "arc-left": (0.4, 0.0, 0.36),
    "arc-right": (0.4, 0.0, -0.36),
}
REAL = {"D04-D05": "first", "D06-D07": "second"}


def experiment(case="demo", command=ZERO, duration=3.0):
    """Rows are (label, mode, requested velocity). No simulated truth in the inputs."""

    def hold(n, label="hold", mode="stand", cmd=ZERO):
        return [(label, mode, cmd)] * n

    if case in REAL:
        pair = REAL[case]
        packed = Path(__file__).with_name(pair + ".npz")
        if packed.exists():
            pins = {
                "first": (
                    1142,
                    "5d1f201918ab797f9e6cd4eba08bd041b5f61f7cfcd2bdf21512c6a33ed848cb",
                ),
                "second": (
                    1166,
                    "6e49ce9a672d5a8508d8c1b61ebd401043f125cd4b59ee3d40b21bbbb62732f1",
                ),
            }
            n, expected = pins[pair]
            with np.load(packed, allow_pickle=False) as z:
                keys = ("u", "q", "dq", "omega", "quat")
                if sorted(z.files) != sorted(keys):
                    raise ValueError("Unexpected replay fields")
                inp = {key: z[key] for key in keys}
            digest = sha256(
                np.concatenate([x.ravel() for x in inp.values()])
                .astype("<f8")
                .tobytes()
            ).hexdigest()
            speeds = inp.pop("u")
            if digest != expected or speeds.shape != (n, 3):
                raise ValueError("Unexpected replay inputs")
            return [(case, "walk", v) for v in speeds], inp
        from .real import checked, MEASURED, SHA, window, observed_initial

        data, _ = window(checked(MEASURED, SHA), list(REAL).index(case))
        return [(case, "walk", v) for v in data["u"]], observed_initial(data)

    steps = hold(65)
    if case in ("posture", "demo"):
        steps += hold(390, "sit", "sit") + hold(510, "rise")
    if case == "stand":
        steps += hold(250)
    if case == "custom" or case in CASES or case == "demo":
        for label in CASES if case == "demo" else [case]:
            steps += hold(
                round(duration / DT), label, "walk", CASES.get(label, command)
            ) + hold(75, "stop")
    return steps, {}


def simulate(steps, initial, viewer=None, *, controller=None):
    w = World(controller=controller)
    if initial:
        w.reset(**initial)
    log = []
    for i, (label, mode, request) in enumerate(steps):
        d = w.data
        obs = np.r_[w.gyro, w.down, w.q_sample, w.dq_sample]
        # Save decision-time state and observations, then integrate to next boundary.
        base = d.qpos[:7].copy()
        vel = d.qvel[:6].copy()
        q, dq = d.qpos[w.qi], d.qvel[w.vi]
        mit = w.step(request, mode)
        log.append(
            (
                label,
                mode,
                request,
                w.controller.velocity.copy(),
                obs,
                base,
                vel,
                q,
                dq,
                mit,
                w.saturation.copy(),
            )
        )
        if viewer is not None and not viewer.draw(w, label, mode, request, i):
            break
    fields = "label mode command accepted observation base velocity q dq mit saturation".split()
    values = {key: np.asarray(v) for key, v in zip(fields, zip(*log), strict=True)}
    u, x, y, z = values["base"][:, 3:7].T
    values.update(
        yaw=np.unwrap(np.arctan2(2 * (u * z + x * y), 1 - 2 * (y * y + z * z))),
        t_ns=np.arange(len(log), dtype=np.int64) * 20_000_000,
        axes=np.asarray(NAMES),
        post_final_qpos=w.data.qpos.copy(),
        post_final_qvel=w.data.qvel.copy(),
    )
    return values


def main(*, controller=None, version="0.1"):
    parser = argparse.ArgumentParser(
        description=f"RoboMotion Core {version} • P30W • offline MuJoCo"
    )
    parser.add_argument(
        "--case",
        choices=["demo", "posture", "stand", "custom", *CASES, *REAL],
        default="demo",
    )
    parser.add_argument(
        "--view", action="store_true", help="show live physics, Esc closes"
    )
    parser.add_argument("--save", type=Path, help="new NPZ, one row per 20 ms")
    for name in ("vx", "vy", "wz"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="drive segment duration in simulated seconds",
    )
    args = parser.parse_args()
    values = (args.vx, args.vy, args.wz)
    if args.case != "custom" and any(x is not None for x in values):
        parser.error("velocity arguments require --case custom")
    cmd = np.array([0.0 if x is None else x for x in values])
    if (
        not np.isfinite(cmd).all()
        or np.any(abs(cmd) > CAP)
        or not 0.02 <= args.duration <= 120
    ):
        parser.error(
            "finite |vx| <= 1, |vy| <= .3, |wz| <= 1.3, .02 <= duration <= 120"
        )
    if args.save and (args.save.exists() or args.save.suffix != ".npz"):
        parser.error("use a new .npz filename")
    steps, initial = experiment(args.case, cmd, args.duration)
    if args.view:
        from .viewer import Display

        with Display() as display:
            log = simulate(steps, initial, display, controller=controller)
    else:
        log = simulate(steps, initial, controller=controller)
    if args.save:
        with args.save.open("xb") as fh:
            np.savez_compressed(fh, **log)
    print(
        json.dumps(
            dict(
                case=args.case,
                frames=len(log["yaw"]),
                complete=len(log["yaw"]) == len(steps),
                hardware_output=False,
                xyz_m=log["post_final_qpos"][:3].tolist(),
                yaw_span_deg=float(np.degrees(np.ptp(log["yaw"]))),
                peak_tilt_deg=float(
                    np.degrees(
                        np.arccos(np.clip(-log["observation"][:, 5], -1, 1))
                    ).max()
                ),
                saturation_events=int(log["saturation"][-1].sum()),
            )
        )
    )


if __name__ == "__main__":
    main()
