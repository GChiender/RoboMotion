"""Read-only numerical audit of G01. Does not call MuJoCo or take optimizer steps."""

from pathlib import Path
from hashlib import sha256
import csv, json, sys
import numpy as np
import torch
from core_v02 import residual_ppo as p

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshots"
ACTIONS = ("原地左转", "原地右转", "左横移", "右横移", "行进左转", "行进右转")


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def data(name):
    return torch.load(SNAP / (name + ".pt"), map_location="cpu", weights_only=True)


def require(value):
    if not value:
        raise ValueError("G01 evidence inconsistent")


def num_steps(x):
    steps = {int(v["step"]) for v in x["opt"]["state"].values()}
    require(len(steps) == 1)
    return steps.pop()


def offsets(x, initial):
    """xy relative to base immediately before request, in the initial yaw frame."""
    w, a, b, c = initial[:, 3:7].T
    h = np.arctan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))
    delta = x[:, :2] - initial[:, :2]
    return (delta[:, 0] + 1j * delta[:, 1]) * np.exp(-1j * h) * 1000.0


@torch.inference_mode()
def audit():
    start = json.loads((HERE / "start.json").read_text())
    end = json.loads((HERE / "end.json").read_text())
    require(start["manifest"] == json.loads(json.dumps(p._manifest())))
    require(sha(HERE / "launch.py.txt") == start["launcher_sha256"])
    events = [json.loads(l) for l in (HERE / "events.jsonl").read_text().splitlines()]
    by = lambda kind: [e for e in events if e["kind"] == kind]
    saved = by("saved")
    for e in saved:
        require(sha(SNAP / e["file"]) == e["sha256"])
    require(len(saved) == 6 and end["status"] == "halted" and end["passed"] == 2)
    require([e["adam_step"] for e in by("update")] == list(range(1, 45)))
    require(len(by("episode")) == end["episodes"] == 36)
    require(sum(e["sample"] for e in by("episode")) * 150 == end["explore"] == 2700)
    require(len(by("episode")) * 150 - end["explore"] == end["deterministic"] == 2700)
    require([tuple(e["command"]) for e in by("episode")] == list(p.COMMANDS) * 6)
    losses = by("loss")
    require(
        len(losses) == 47
        and np.isfinite([[e["kl"], e["objective"]] for e in losses]).all()
    )
    require(max(e["kl"] for e in losses[:-1]) <= 0.03 < losses[-1]["kl"])
    minibatches = [e for e in losses if e["n"] == 150]
    require([e["updates"] for e in minibatches] == list(range(45)))
    base = data("baseline")["data"]
    require(not base["sampled"].any() and not torch.count_nonzero(base["delta"]))
    net = p.policy()
    rows, summary, checks = [], [], []
    for i in range(3):
        before = data(f"behavior-{i}")
        after = data(f"candidate-{i}" if i < 2 else "halted")
        train = before["data"]
        require(train["sampled"].all() and train["observation"].shape == (6, 150, 265))
        require(num_steps(after) == [18, 36, 44][i])
        if i:
            require(num_steps(before) == 18 * i)
            prev = data(f"candidate-{i - 1}")
            for k, v in prev["net"].items():
                require(torch.equal(v, before["net"][k]))
            require(torch.equal(prev["rng"], before["rng"]))
            test = prev["data"]
            p.check_candidate(base, test)
        else:
            test = base
        require(not test["sampled"].any())
        for d in (test, train):
            require(all(torch.isfinite(t).all() for t in d.values()))
            require(torch.equal(d["reward"], -d["costs"].sum(-1).float()))
            require(
                not d["truncated"].any()
                and d["terminated"][:, -1].all()
                and d["terminated"].sum() == 6
            )
        net.load_state_dict(before["net"])
        for d in (train, test):
            dist, value = p.distribution(net, d["observation"])
            require((dist.log_prob(d["raw"]) - d["old_logp"]).abs().max() <= 1e-4)
            require((value - d["value"]).abs().max() <= 1e-4)
            if d is test:
                require(torch.allclose(dist.mean, d["raw"], atol=1e-5, rtol=0))
        # Reconstruct the recorded draw and shuffle order from the checkpoint RNG only.
        rng = torch.Generator(device="cpu").set_state(before["rng"])
        fixed = torch.full((16,), 0.2)
        for obs, raw in zip(
            train["observation"].flatten(0, 1), train["raw"].flatten(0, 1)
        ):
            require(torch.equal(torch.normal(net(obs)[:16], fixed, generator=rng), raw))
        for _ in range(3 if i < 2 else 2):
            order = torch.randperm(900, generator=rng)
        require(torch.equal(rng.get_state(), after["rng"]))
        net.load_state_dict(after["net"])
        samples = p._samples(train)
        objective, kl = p.loss(net, *samples)
        if i < 2:
            require(kl.item() == [e["kl"] for e in losses if e["n"] == 900][i])
        else:
            require(
                after["approved_for_use"] is False
                and num_steps(after) == end["updates"]
            )
            idx = order[300:450]
            obj, trigger = p.loss(net, *(x[idx] for x in samples))
            require(
                trigger.item() == losses[-1]["kl"]
                and obj.item() == losses[-1]["objective"]
            )
        rec = minibatches[18 * i : 18 * i + len(after["stats"])]
        require([(e["objective"], e["kl"]) for e in rec] == after["stats"])
        checks.append(
            dict(
                round=i + 1,
                accepted_steps=len(rec),
                max_accepted_pre_kl=max(e["kl"] for e in rec),
                full_kl=kl.item(),
                rejected_pre_kl=trigger.item() if i == 2 else None,
                sampled_clips=int(
                    train["saturation"].sum() + train["stop_saturation"].sum()
                ),
            )
        )
        batch = [e for e in by("episode") if not e["sample"]][6 * i : 6 * i + 6]
        origin = test["initial"].numpy()
        travel = offsets(test["state"][:, -1].numpy(), origin)
        settled = offsets(np.array([e["end_pose"] for e in batch]), origin)
        ret = test["reward"].double().sum(1).numpy()
        metric = p._metrics(test)
        rms = np.asarray(metric["tracking_rmse_vx_vy_wz"])
        for j, name in enumerate(ACTIONS):
            rows.append(
                dict(
                    stage=("V0.2", "第1轮", "第2轮")[i],
                    motion=name,
                    total_return=ret[j],
                    vx_rmse_m_s=rms[j, 0],
                    vy_rmse_m_s=rms[j, 1],
                    wz_rmse_rad_s=rms[j, 2],
                    x_request_end_mm=travel[j].real,
                    y_request_end_mm=travel[j].imag,
                    x_stop_mm=settled[j].real,
                    y_stop_mm=settled[j].imag,
                    stop_speed_m_s=float(test["stop"][j, :3].norm()),
                    stop_rate_rad_s=float(test["stop"][j, 3:].norm()),
                    clips=int(test["saturation"][j].sum()),
                    stop_clips=int(test["stop_saturation"][j].sum()),
                )
            )
        summary.append(dict(round=i, mean_episode_return=float(ret.mean()), **metric))
    return dict(
        id=start["id"],
        rounds=summary,
        updates=checks,
        control_ticks=36 * 290,
        snapshots={f.name: sha(f) for f in sorted(SNAP.glob("*.pt"))},
        material={
            f: sha(HERE / f)
            for f in ["events.jsonl", "start.json", "end.json", "audit.py"]
        },
    ), rows


if __name__ == "__main__":
    results, rows = audit()
    if sys.argv[1:] == ["--save-local"]:
        with (HERE / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with (HERE / "audit.json").open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
    print(results["updates"])
    print(
        "deterministic mean returns",
        [r["mean_episode_return"] for r in results["rounds"]],
    )
    print(
        "left/right longitudinal mm at rest",
        [[round(r["x_stop_mm"], 5) for r in rows[2 + i : 4 + i]] for i in (0, 6, 12)],
    )
    print("G01 checked, no new rollouts or parameter updates.")
