"""G01-only offline diagnostics and a proposed command grid. No optimizer or simulator."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from core_v02 import residual_ppo as p
from core_v02.residual import LIMIT, SLEW

HERE = Path(__file__).resolve().parent
GROUP = HERE / "group01"
GRID = HERE.parent / "final/flat.csv"
AUDIT_SHA = "b04ef3d361ebdd951f0deb295952b9af4d635319cf2b422f678c99d0cd921dc2"
NAMES = ("原地左转", "原地右转", "左横移", "右横移", "行进左转", "行进右转")


def gaussian_kl(old, new):
    """KL of the raw independent Gaussians, σ=0.2 in the frozen source."""
    return 0.5 * ((old - new) / 0.2).square().sum(-1)


def clip_counts(ratio, adv):
    outside = (ratio > 1.2) | (ratio < 0.8)
    clipped = ((ratio > 1.2) & (adv > 0)) | ((ratio < 0.8) & (adv < 0))
    return int(outside.sum()), int(clipped.sum())


def slew_mask(delta, requested, bound):
    previous = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), dim=1)
    return (requested - previous).abs() > bound


def partition(commands):
    """Return strata in catalogue order, NOT their execution order."""
    catalogue = set(map(tuple, commands))
    fixed = p.COMMANDS[:4]
    vmax, _, yaw = p.COMMANDS[4]
    if not set(fixed).issubset(catalogue):
        raise ValueError("missing original spin or lateral command")
    # Existing 0.1 m/s grid. Two yaw levels from the V0.2 flat sweep.
    strata, reserved = [], []
    for speed in (i / 10 for i in range(1, round(10 * vmax) + 1)):
        pair = ((speed, 0.0, yaw), (speed, 0.0, -yaw))
        hold = ((speed, 0.0, 0.18), (speed, 0.0, -0.18))
        if not set(pair + hold).issubset(catalogue):
            raise ValueError(f"incomplete arc grid at {speed} m/s")
        strata.append(fixed + pair)
        reserved.extend(hold)
    return strata, reserved


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"input changed: {path}")


def predict(state, obs):
    # Use the saved layers directly, without constructing random model parameters.
    for i in (0, 2, 4):
        obs = linear(obs, state[f"{i}.weight"], state[f"{i}.bias"])
        if i != 4:
            obs = torch.tanh(obs)
    return obs[..., :16], obs[..., 16]


def summarize(before, after, evaluation, reference):
    data = before["data"]
    obs, raw, logp, adv, target = p._samples(data)
    if obs.shape != (900, 265) or evaluation["sampled"].any():
        raise ValueError(
            "expected six complete training and six deterministic trajectories"
        )
    commands = torch.tensor(p.COMMANDS, dtype=obs.dtype)[:, None, :].expand(6, 150, 3)
    for batch in (data, evaluation):
        if not torch.equal(batch["observation"][:, :, -3:], commands):
            raise ValueError("unexpected command or trajectory order")
    matched = torch.ones(6, dtype=torch.bool)
    for key in ("initial", "initial_active", "shaped", "delay_steps"):
        matched &= (data[key] == evaluation[key]).reshape(6, -1).all(1)
    matched &= (data["observation"][:, 0] == evaluation["observation"][:, 0]).all(1)

    old_mu, value = predict(before["net"], obs)
    new_mu, new_value = predict(after["net"], obs)
    old = torch.distributions.Normal(old_mu, 0.2)
    new = torch.distributions.Normal(new_mu, 0.2)
    torch.testing.assert_close(old.log_prob(raw).sum(-1), logp, atol=1e-4, rtol=0)
    torch.testing.assert_close(
        value, data["value"].flatten().float(), atol=1e-4, rtol=0
    )
    kl = gaussian_kl(old_mu.double(), new_mu.double()).view(6, 150)
    torch.testing.assert_close(
        kl.flatten().float(), torch.distributions.kl_divergence(old, new).sum(-1)
    )
    log_ratio = new.log_prob(raw).sum(-1) - logp
    ratio = log_ratio.exp()
    approx = float((ratio - 1 - log_ratio).mean())
    if abs(approx - reference["full_kl"]) > 1e-6:
        raise ValueError("sample KL did not reproduce the original audit")
    outside, clipped = clip_counts(ratio, adv)
    if clipped != int((p.surrogate(ratio, adv) < ratio * adv).sum()):
        raise ValueError("one-sided clipping mismatch")

    limit, bound = map(torch.as_tensor, (LIMIT, SLEW))
    request = limit * data["raw"].double().tanh()
    delta = data["delta"]
    slew = slew_mask(delta, request, bound)
    prev = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), dim=1)
    # In G01 there is no extra travel projection. Fail if this assumption changes.
    torch.testing.assert_close(
        prev + (request - prev).clamp(-bound, bound), delta, rtol=0, atol=1e-12
    )
    costs = data["costs"].sum((1, 2))
    adv, target, value = [x.view(6, 150) for x in (adv, target, value)]

    def ev(v):
        return float(1 - (target - v.view_as(target)).var() / target.var())

    per_command = []
    for i, name in enumerate(NAMES):
        per_command.append(
            dict(
                name=name,
                command=p.COMMANDS[i],
                ticks=150,
                raw_gaussian_kl=float(kl[i].mean()),
                positive_normalized_advantage=int((adv[i] > 0).sum()),
                mean_value=float(value[i].mean()),
                mean_lambda_target=float(target[i].mean()),
                cost=float(costs[i]),
                slew_axis_ticks=int(slew[i].sum()),
                motor_clips=int(
                    data["saturation"][i].sum() + data["stop_saturation"][i].sum()
                ),
            )
        )
    return dict(
        round=reference["round"],
        accepted_steps=reference["accepted_steps"],
        matched_initial_commands=int(matched.sum()),
        full_sample_kl=approx,
        full_gaussian_kl=float(kl.mean()),
        arc_kl_share=float(kl[4:].sum() / kl.sum()),
        lateral_cost_share=float(costs[2:4].sum() / costs.sum()),
        ev_before=ev(value),
        ev_after_fixed_targets=ev(new_value),
        outside_ratio_band=outside,
        one_sided_clips=clipped,
        slew_axis_ticks=int(slew.sum()),
        slew_control_ticks=int(slew.any(-1).sum()),
        motor_clips=sum(row["motor_clips"] for row in per_command),
        per_command=per_command,
    )


@torch.inference_mode()
def report():
    verify(GROUP / "audit.json", AUDIT_SHA)
    audit = json.loads((GROUP / "audit.json").read_text())
    verify(GROUP / "start.json", audit["material"]["start.json"])
    start = json.loads((GROUP / "start.json").read_text())
    if start["manifest"] != json.loads(json.dumps(p._manifest())):
        raise ValueError("source, plant, command or runtime drift")

    def read(name):
        path = GROUP / "snapshots" / f"{name}.pt"
        verify(path, audit["snapshots"][path.name])
        return torch.load(path, weights_only=True, map_location="cpu")

    evaluation = read("baseline")["data"]
    rounds = []
    for i, ref in enumerate(audit["updates"]):
        before = read(f"behavior-{i}")
        after = read(f"candidate-{i}" if i < 2 else "halted")
        rounds.append(summarize(before, after, evaluation, ref))
        if i < 2:
            evaluation = after["data"]
    verify(GRID, "ea6fe9cb52532de0496a75cd9f70f20ff39a8eadf145dd5b76adbec9fdb039f7")
    with GRID.open(newline="") as f:
        strata, reserved = partition(
            tuple(float(row[k]) for k in ("vx", "vy", "wz"))
            for row in csv.DictReader(f)
        )
    seed = start["manifest"]["seed"]
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(strata))
    proposal = dict(
        approved=False,
        budget=start["budget"],
        permutation_seed=seed,
        arc_speed_m_s_by_round=[strata[i][4][0] for i in order],
        commands_by_round=[strata[i] for i in order],
        excluded_from_training=reserved,
    )
    return dict(
        group=start["id"],
        source_audit_sha256=AUDIT_SHA,
        grid_sha256=sha256(GRID.read_bytes()).hexdigest(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        rounds=rounds,
        new_samples=0,
        new_updates=0,
        proposal_only=proposal,
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, ensure_ascii=False, allow_nan=False))
