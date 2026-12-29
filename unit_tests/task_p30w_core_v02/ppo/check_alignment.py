"""Read-only D development checks with no training examples or network updates."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from core_v01.__main__ import experiment
from core_v01.world import World
from core_v02.controller import Controller
from core_v02.residual import History, Residual
from core_v02.residual_ppo import SEED, distribution, policy, preflight


@torch.no_grad()
def compare(actor, case):
    fixture, initial = experiment(case)
    baseline = World(controller=Controller())
    wrapped = World(controller=Residual(baseline.joint_range, enabled=True))
    baseline.reset(**initial)
    wrapped.reset(**initial)
    history = History()
    digest = sha256()
    for t, (_, mode, cmd) in enumerate(fixture):
        if mode != "walk":
            raise ValueError("expected D continuous turn")
        obs = torch.from_numpy(history.observe(wrapped, cmd))
        dist, _ = distribution(actor, obs)
        wrapped.controller.request(dist.mean.numpy())
        baseline.step(cmd)
        wrapped.step(cmd)
        for left, right in (
            (wrapped.mit, baseline.mit),
            (wrapped.active, baseline.active),
            (wrapped.data.qpos, baseline.data.qpos),
            (wrapped.data.qvel, baseline.data.qvel),
            (wrapped.saturation, baseline.saturation),
        ):
            if not np.array_equal(left, right):
                raise ValueError(f"residual changed {case} at tick {t}")
            digest.update(left.tobytes())
    return {"matched_ticks": len(fixture), "trace_sha256": digest.hexdigest()}


if __name__ == "__main__":
    torch.manual_seed(SEED)
    net = policy()
    report = preflight()
    report["D_analytic_vs_zero"] = {
        case: compare(net, case) for case in ("D04-D05", "D06-D07")
    }
    root = Path(__file__).resolve().parents[3] / "Tools/p30w_motion"
    for source, expected in report["source_sha256"].items():
        if sha256((root / source).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"source changed during verification: {source}")
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(report, indent=2, allow_nan=False))
