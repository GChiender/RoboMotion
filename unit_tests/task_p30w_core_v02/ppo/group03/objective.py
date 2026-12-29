"""Rebuild G03 cost terms and a published per-trajectory statistic from offline arrays."""

import json
import sys
import numpy as np
import torch

from core_v01.controller import NAMES
from group02.run import digest, ensure, read, write
from group03.audit import network
from group03.replay import ROOT, REPLAY, g2, verified_inputs

LIMITS = np.repeat([0.004, 0.006, 0.006, 0.15], 4)
NAMES_COST = ("forward", "lateral", "yaw", "slew", "torque", "stop")


def costs(data):
    # The original path used mj_quat2Mat. Here project world linear velocity
    # onto the first two body axes directly from the saved wxyz quaternion.
    state = data["state"]
    w, x, y, z = np.moveaxis(state[:, :, 3:7], -1, 0)
    np.testing.assert_allclose(w * w + x * x + y * y + z * z, 1, atol=1e-10, rtol=0)
    u, v, h = np.moveaxis(state[:, :, 23:26], -1, 0)
    vx = (
        (1 - 2 * (y * y + z * z)) * u
        + 2 * (x * y + w * z) * v
        + 2 * (x * z - w * y) * h
    )
    vy = (
        2 * (x * y - w * z) * u
        + (1 - 2 * (x * x + z * z)) * v
        + 2 * (y * z + w * x) * h
    )
    velocity = np.stack([vx, vy, state[:, :, 28]], axis=-1)
    np.testing.assert_allclose(velocity, data["velocity"], atol=1e-12, rtol=0)
    terms = np.zeros((*vx.shape, 6))
    terms[:, :, :3] = ((velocity - data["shaped"]) / [0.4, 0.16, 0.36]) ** 2
    d = data["delta"]
    increments = np.diff(d, axis=1, prepend=np.zeros_like(d[:, :1]))
    terms[:, :, 3] = 0.1 * ((increments / LIMITS) ** 2).mean(axis=-1)
    terms[:, :, 4] = data["saturation"].sum(axis=-1) / 40
    stop = data["stop"]
    terms[:, -1, 5] = (
        np.linalg.norm(stop[:, :3], axis=1) / 0.03
        + np.linalg.norm(stop[:, 3:], axis=1) / 0.06
        + data["stop_saturation"].sum(axis=-1) / 40
    )
    return terms


def trajectory_estimate(log_ratio):
    ensure(
        log_ratio.shape == (6, 150) and np.isfinite(log_ratio).all(), "not a full round"
    )
    totals = -log_ratio.astype(float).sum(axis=-1)
    return dict(
        per_episode=totals.tolist(),
        mean_sum=float(totals.mean()),
        per_tick=float(totals.mean() / 150),
    )


def inspect(data):
    a = {k: v.numpy() for k, v in data.items()}
    calc = costs(a)
    np.testing.assert_allclose(calc, a["costs"], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(-a["costs"].sum(-1).astype("float32"), a["reward"])
    mean = calc.sum(axis=1).mean(axis=0)
    abs_delta = np.abs(a["delta"]).max(axis=(0, 1))
    ensure((abs_delta <= LIMITS + 1e-12).all(), "out-of-range applied residual")
    return dict(
        episodes=len(calc),
        steps=int(calc.shape[0] * calc.shape[1]),
        mean_cost=dict(zip(NAMES_COST, mean.tolist(), strict=True)),
        total=float(mean.sum()),
        reward_cost=float(-a["reward"].astype(float).sum(axis=1).mean()),
        worst_abs_difference=float(np.abs(calc - a["costs"]).max()),
        residual_peak=dict(zip(NAMES, abs_delta.tolist(), strict=True)),
        peak_fraction_by_axis=(abs_delta / LIMITS).tolist(),
    )


@torch.no_grad()
def evaluate():
    verified_inputs()
    result = {
        "arc8": {},
        "original6": {},
        "rounds": [],
        "source_sha256": {"objective.py": digest(ROOT / "objective.py")},
    }

    def archive(path):
        result["source_sha256"][str(path.relative_to(ROOT.parent))] = digest(path)
        return read(path)

    for key, loc in [
        ("analytic", g2.ROOT / "holdout"),
        ("g02", g2.ROOT / "holdout"),
        ("g03", REPLAY),
    ]:
        arc = loc / (key + ".pt")
        if key == "g03":
            ensure(
                digest(arc) == json.loads((REPLAY / "end.json").read_text())["sha256"],
                "unverified evaluation record",
            )
        result["arc8"][key] = inspect(archive(arc)["data"])
        loc = (ROOT if key == "g03" else g2.ROOT) / "snapshots"
        six = loc / ("baseline.pt" if key == "analytic" else "candidate-1.pt")
        result["original6"][key] = inspect(archive(six)["data"])
    for i in range(3):
        d = archive(ROOT / "snapshots" / f"behavior-{i}.pt")["data"]
        model = archive(
            ROOT / "snapshots" / (f"candidate-{i}.pt" if i < 2 else "halted.pt")
        )
        post = network(model["net"])
        dist, _ = g2.p.distribution(post, d["observation"].reshape(900, -1))
        log_ratio = (
            dist.log_prob(d["raw"].reshape(900, -1))
            - d["old_logp"].reshape(900).float()
        )
        result["rounds"].append(
            dict(
                round=i + 1,
                behavior=inspect(d),
                trajectory=trajectory_estimate(log_ratio.reshape(6, 150).numpy()),
                sample_kl=float((log_ratio.exp() - 1 - log_ratio).mean()),
            )
        )
    return result


if __name__ == "__main__":
    result = evaluate()
    if sys.argv[1:] == ["--save-local"]:
        write(ROOT / "objective.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
