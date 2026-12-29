"""CPU-only MuJoCo rollout and candidate PPO update for simulation."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

from core_v01.world import World
from .residual import History, LIMIT, Residual


def gae(reward, value, *, gamma=0.99, lam=0.95):
    """Rows are complete finite maneuvers, including terminal stop cost."""
    adv = torch.empty_like(reward)
    future = bootstrap = 0.0
    for t in reversed(range(reward.size(1))):
        error = reward[:, t] + gamma * bootstrap - value[:, t]
        future = error + gamma * lam * future
        adv[:, t] = future
        bootstrap = value[:, t]
    return adv


def surrogate(ratio, advantage):
    return torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)


# One candidate group, under development. 3 s velocity request at 50 Hz.
COMMANDS = (
    (0.0, 0.0, 0.36),
    (0.0, 0.0, -0.36),
    (0.0, 0.16, 0.0),
    (0.0, -0.16, 0.0),
    (0.4, 0.0, 0.36),
    (0.4, 0.0, -0.36),
)
SEED = 17
STEPS = 150
ZERO = (0.0, 0.0, 0.0)


def policy():
    net = nn.Sequential(
        nn.Linear(265, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 17)
    )
    # The deterministic policy must start from exactly zero residual and value.
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def distribution(net, obs):
    head = net(obs)
    # Ratios use unprojected Gaussian samples. Tanh + slew + caps belong to the environment.
    dist = Independent(Normal(head[..., :16], 0.2), 1)
    return dist, head[..., 16]


def _velocity(w):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, w.data.qpos[3:7])
    body = mat.reshape(3, 3).T @ w.data.qvel[:3]
    return np.r_[body[:2], w.data.qvel[5]]


@torch.no_grad()
def episode(actor, command, *, sample):
    """One fixed maneuver, no shuffling and no policy updates inside the episode."""
    if tuple(command) not in COMMANDS:
        raise ValueError("not in the candidate command set")
    world = World()
    history = History()
    world.controller = ctl = Residual(world.joint_range, enabled=True)
    if tuple(ctl.names) != world.names:
        raise ValueError("controller joint order")
    world.reset()
    for _ in range(65):
        world.step(ZERO, "stand")
    rows = defaultdict(list)
    initial = np.r_[world.data.qpos, world.data.qvel]
    initial_active = world.active.copy()
    for _ in range(STEPS):
        obs = torch.from_numpy(history.observe(world, command))
        dist, value = distribution(actor, obs)
        raw = dist.sample() if sample else dist.mean
        before = world.saturation.copy()
        prev = ctl.delta.copy()
        ctl.request(raw.numpy())
        world.step(command)
        velocity = _velocity(world)  # privileged simulation data, for scoring only
        error = (velocity - ctl.velocity) / [0.4, 0.16, 0.36]
        clipped = world.saturation - before
        costs = np.r_[
            error**2,
            0.1 * np.mean(((ctl.delta - prev) / LIMIT) ** 2),
            clipped.sum() / world.period,
            0.0,
        ]
        rows["observation"].append(obs.numpy())
        rows["raw"].append(raw.numpy())
        rows["old_logp"].append(dist.log_prob(raw).item())
        rows["value"].append(value.item())
        rows["delta"].append(ctl.delta.copy())
        rows["mit"].append(world.mit.copy())
        rows["end_active"].append(world.active.copy())
        rows["costs"].append(costs)
        rows["saturation"].append(clipped)
        rows["shaped"].append(ctl.velocity.copy())
        rows["velocity"].append(velocity)
        rows["state"].append(np.r_[world.data.qpos, world.data.qvel])

    # End of the finite task includes braking by the analytic controller.
    stop_start = world.saturation.copy()
    for _ in range(75):
        world.step(ZERO, "stand")
    stop = world.data.qvel[:6]
    rows["costs"][-1][-1] = (
        np.linalg.norm(stop[:3]) / 0.03
        + np.linalg.norm(stop[3:]) / 0.06
        + (world.saturation - stop_start).sum() / world.period
    )
    result = {k: torch.as_tensor(np.asarray(v)) for k, v in rows.items()}
    result["sampled"] = torch.tensor(bool(sample))
    result["terminated"] = torch.arange(STEPS) == STEPS - 1
    result["truncated"] = torch.zeros(STEPS, dtype=torch.bool)
    result["initial"] = torch.from_numpy(initial)
    result["initial_active"] = torch.from_numpy(initial_active)
    result["delay_steps"] = torch.from_numpy(world.delay.copy())
    result["stop"] = torch.from_numpy(stop.copy())
    result["stop_saturation"] = torch.from_numpy(world.saturation - stop_start)
    result["reward"] = -result["costs"].sum(-1).float()
    if any(not torch.isfinite(t).all() for t in result.values()):
        raise FloatingPointError("nonfinite rollout")
    return result


@torch.no_grad()
def checked_batch(net, trajectories):
    batch = {k: torch.stack([t[k] for t in trajectories]) for k in trajectories[0]}
    dist, value = distribution(net, batch["observation"])
    reproduced = dist.log_prob(batch["raw"])
    if not torch.allclose(reproduced, batch["old_logp"].float(), atol=1e-4, rtol=0):
        raise ValueError("behavior probability mismatch")
    if not torch.allclose(value, batch["value"].float(), atol=1e-4, rtol=0):
        raise ValueError("behavior value mismatch")
    return batch


def loss(net, obs, raw, old_logp, advantages, target):
    dist, predicted = distribution(net, obs)
    log_ratio = dist.log_prob(raw) - old_logp
    ratio = log_ratio.exp()
    actor_loss = -surrogate(ratio, advantages).mean()
    critic_loss = (predicted - target).square().mean()
    kl = (ratio - 1.0 - log_ratio).mean()
    return actor_loss + 0.5 * critic_loss, kl


def _samples(batch):
    if not batch["sampled"].all():
        raise ValueError("PPO requires stochastic behavior samples")
    done = batch["terminated"]
    if batch["truncated"].any() or done[:, :-1].any() or not done[:, -1].all():
        raise ValueError("PPO requires complete finite maneuvers")
    v = batch["value"].float()
    adv = gae(batch["reward"], v)
    target = adv + v
    normalized = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)
    return tuple(
        x.flatten(0, 1)
        for x in (
            batch["observation"],
            batch["raw"],
            batch["old_logp"].float(),
            normalized,
            target,
        )
    )


def _rollout(net, *, sample):
    return checked_batch(net, [episode(net, c, sample=sample) for c in COMMANDS])


def _metrics(batch):
    rms = (batch["velocity"] - batch["shaped"]).square().mean(dim=1).sqrt()
    stop = batch["stop"]
    return {
        "steps": batch["raw"].numel() // 16,
        "tracking_rmse_vx_vy_wz": rms.tolist(),
        "peak_residual": (batch["delta"].abs().amax(dim=(0, 1))).tolist(),
        "clipped_steps_by_axis": (
            batch["saturation"].sum(dim=(0, 1)) + batch["stop_saturation"].sum(0)
        ).tolist(),
        "max_stop_speed": torch.linalg.norm(stop[:, :3], dim=1).max().item(),
        "max_stop_rate": torch.linalg.norm(stop[:, 3:], dim=1).max().item(),
    }


def _manifest():
    here = Path(__file__).resolve().parent
    files = [
        here / name for name in ("controller.py", "residual.py", "residual_ppo.py")
    ] + [
        here.parent / "core_v01" / name
        for name in ("controller.py", "world.py", "plant.json", "plant.xml")
    ]
    return {
        "seed": SEED,
        "commands": COMMANDS,
        "simulation_only": True,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "source_sha256": {
            str(p.relative_to(here.parent)): sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }


@torch.no_grad()
def preflight():
    """Read-only self check. Never constructs an optimizer or writes a checkpoint."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = policy()
        baseline = _rollout(net, sample=False)
        if torch.count_nonzero(baseline["delta"]):
            raise RuntimeError("nonzero deterministic initialization")
        batch = _rollout(net, sample=True)
        objective, kl = loss(net, *_samples(batch))
        if not torch.isfinite(objective) or not torch.isfinite(kl):
            raise FloatingPointError("invalid initial objective")
        return {
            **_manifest(),
            "gradient_updates": 0,
            "initial_loss": objective.item(),
            "initial_kl": kl.item(),
            "analytic": _metrics(baseline),
            "stochastic": _metrics(batch),
        }


def _save(path, data):
    # Training creates a brand new group directory. Expose only whole files.
    temporary = path.with_suffix(".part")
    with temporary.open("xb") as f:
        torch.save(data, f)
    temporary.rename(path)


def check_candidate(baseline, test):
    """Compare every maneuver and axis separately in drive and brake phases."""
    if (test["saturation"].sum(1) > baseline["saturation"].sum(1)).any() or (
        test["stop_saturation"] > baseline["stop_saturation"]
    ).any():
        raise RuntimeError("candidate saturation regression")
    stop = test["stop"]
    if (torch.linalg.norm(stop[:, :3], dim=1) >= 0.03).any() or (
        torch.linalg.norm(stop[:, 3:], dim=1) >= 0.06
    ).any():
        raise RuntimeError("candidate braking regression")


def train(output):
    """Proposed CPU experiment only. Call explicitly after group approval; no CLI route."""
    out = Path(output)
    out.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    net = policy()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    baseline = _rollout(net, sample=False)
    _save(out / "baseline.pt", dict(manifest=_manifest(), data=baseline))
    for cycle in range(4):
        # Archive the behavior snapshot and on-policy samples before any optimizer step.
        rng = torch.get_rng_state()
        batch = _rollout(net, sample=True)
        _save(
            out / f"behavior-{cycle}.pt",
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                rng=rng,
                data=batch,
            ),
        )
        samples = _samples(batch)
        stats = []
        for _ in range(3):
            for index in torch.randperm(samples[0].shape[0]).split(150):
                objective, kl = loss(net, *(x[index] for x in samples))
                if not torch.isfinite(objective) or not torch.isfinite(kl) or kl > 0.03:
                    raise FloatingPointError("invalid PPO update or KL stop")
                opt.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
                opt.step()
                stats.append((objective.item(), kl.item()))
        with torch.no_grad():
            objective, kl = loss(net, *samples)
            if not torch.isfinite(objective) or not torch.isfinite(kl) or kl > 0.03:
                raise FloatingPointError("invalid post-update objective or KL stop")
        test = _rollout(net, sample=False)
        report = _metrics(test)
        _save(
            out / f"candidate-{cycle}.pt",
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                rng=torch.get_rng_state(),
                stats=stats,
                report=report,
                data=test,
            ),
        )
        check_candidate(baseline, test)
    return report


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(
        description="CPU MuJoCo preflight only. No training."
    ).parse_args()
    print(json.dumps(preflight(), indent=2, allow_nan=False))
