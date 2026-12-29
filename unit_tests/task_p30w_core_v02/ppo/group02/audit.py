"""Numerical verification of the recorded G02 run. No simulation or updates."""

import json
import sys
import torch
from holdout_eval import locked_models
from run import ROOT, SNAP, RESERVED, commands, read, digest, ensure, write, p


def load(name):
    return read(SNAP / (name + ".pt"))


def verify_actions(net, data, cmds, sampled):
    ensure(all(torch.isfinite(t).all() for t in data.values()), "non-finite")
    ensure((data["sampled"] == sampled).all(), "rollout type")
    ensure(
        torch.equal(
            data["observation"][:, :, -3:],
            torch.tensor(cmds)[:, None, :].expand(-1, 150, -1),
        ),
        "command drift",
    )
    ensure(
        torch.equal(-data["costs"].sum(-1).float(), data["reward"]), "reward changed"
    )
    ensure(
        not data["truncated"].any()
        and torch.equal(
            data["terminated"], (torch.arange(150) == 149).expand(len(cmds), 150)
        ),
        "partial maneuver",
    )
    dist, v = p.distribution(net, data["observation"])
    torch.testing.assert_close(v, data["value"].float(), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        dist.log_prob(data["raw"]), data["old_logp"].float(), atol=1e-4, rtol=0
    )
    if not sampled:
        torch.testing.assert_close(dist.mean, data["raw"], atol=1e-5, rtol=0)
    return dist


def verify_rng(before, after, net, k):
    # Restore the saved generator privately. No fresh environment observations.
    rng = torch.Generator().set_state(before["rng"])
    d = before["data"]
    for obs, raw in zip(
        d["observation"].reshape(-1, 265), d["raw"].reshape(-1, 16), strict=True
    ):
        mu = net(obs)[:16]
        ensure(
            torch.equal(torch.normal(mu, torch.full_like(mu, 0.2), generator=rng), raw),
            "behavior draw",
        )
    for _ in range(min(3, 1 + k // 6)):
        order = torch.randperm(900, generator=rng)
    ensure(torch.equal(after["rng"], rng.get_state()), "generator drift")
    return order.split(150)[k % 6]


@torch.no_grad()
def audit():
    engine, nets, sources = locked_models()
    end = json.loads((ROOT / "end.json").read_text())
    ensure(
        [
            end[k]
            for k in (
                "status",
                "explore",
                "updates",
                "passed",
                "deterministic",
                "episodes",
            )
        ]
        == ["halted", 2700, 44, 2, 2700, 36],
        "ledger changed",
    )
    events = [
        json.loads(line) for line in (ROOT / "events.jsonl").read_text().splitlines()
    ]

    def by(k):
        return [e for e in events if e["kind"] == k]

    ensure([e["adam_step"] for e in by("update")] == list(range(1, 45)), "Adam steps")
    ensure(len(by("saved")) == 7, "snapshots")
    losses = by("loss")
    small = [e for e in losses if e["n"] == 150]
    full = [e for e in losses if e["n"] == 900]
    ensure(
        [e["updates"] for e in small] == list(range(45))
        and [e["updates"] for e in full] == [18, 36],
        "loss count",
    )
    ensure(
        all(e["kl"] <= 0.03 for e in losses[:-1]) and losses[-1]["kl"] > 0.03,
        "stop threshold",
    )
    ensure(
        torch.isfinite(torch.tensor([[e["kl"], e["objective"]] for e in losses])).all(),
        "nonfinite loss",
    )
    expected = [
        (sample, list(cmd))
        for i in range(3)
        for sample in (False, True)
        for cmd in (commands(i) if sample else p.COMMANDS)
    ]
    ensure(
        [(e["sample"], e["command"]) for e in by("episode")] == expected,
        "command order",
    )
    base = load("baseline")["data"]
    verify_actions(nets["analytic"], base, p.COMMANDS, False)
    rounds = []
    with torch.device("meta"):
        net = engine.policy().eval()
    for i, k in enumerate((18, 18, 8)):
        before = load(f"behavior-{i}")
        after = load(f"candidate-{i}" if i < 2 else "halted")
        if i:
            prev = load(f"candidate-{i - 1}")
            ensure(
                all(
                    torch.equal(prev["net"][key], x) for key, x in before["net"].items()
                )
                and torch.equal(prev["rng"], before["rng"]),
                "round link",
            )
        ensure(
            {int(a["step"]) for a in after["opt"]["state"].values()} == {18 * i + k},
            "step mismatch",
        )
        ensure(
            after["stats"]
            == [(e["objective"], e["kl"]) for e in small[18 * i : 18 * i + k]],
            "accepted update mismatch",
        )
        net.load_state_dict(before["net"], assign=True)
        data = before["data"]
        old = verify_actions(net, data, commands(i), True)
        idx = verify_rng(before, after, net, k)
        batch = p._samples(data)
        net.load_state_dict(after["net"], assign=True)
        _, approx = p.loss(net, *batch)
        new, _ = p.distribution(net, data["observation"])
        kl = torch.distributions.kl_divergence(old, new).double()
        if i < 2:
            ensure(full[i]["kl"] == float(approx), "post-update KL")
            verify_actions(net, after["data"], p.COMMANDS, False)
            p.check_candidate(base, after["data"])
        else:
            ensure(after["approved_for_use"] is False, "halted weights")
            obj, trigger = p.loss(net, *(x[idx] for x in batch))
            ensure(
                float(obj) == small[-1]["objective"]
                and float(trigger) == small[-1]["kl"],
                "rejected step",
            )
        total = data["costs"].sum((1, 2))
        ratio = (new.log_prob(data["raw"]).flatten() - batch[2]).exp()
        adv = batch[3]
        clipped = p.surrogate(ratio, adv) < ratio * adv
        rounds.append(
            dict(
                round=i + 1,
                speed=commands(i)[4][0],
                steps=k,
                full_sample_kl=float(approx),
                full_gaussian_kl=float(kl.mean()),
                per_command_kl=kl.mean(1).tolist(),
                arc_kl_share=float(kl[4:].sum() / kl.sum()),
                lateral_cost_share=float(total[2:4].sum() / total.sum()),
                positive_normalized_advantage=(adv.view(6, 150) > 0).sum(1).tolist(),
                ratio_outside=int(((ratio < 0.8) | (ratio > 1.2)).sum()),
                one_sided_clips=int(clipped.sum()),
                clips_by_axis=(
                    data["saturation"].sum((0, 1)) + data["stop_saturation"].sum(0)
                ).tolist(),
            )
        )
    folder = ROOT / "holdout"
    info = json.loads((folder / "end.json").read_text())
    log = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    ensure(len(log) == 24 and all(not e["sample"] for e in log), "evaluation count")
    for label, net in nets.items():
        file = folder / (label + ".pt")
        ensure(info["sha256"][label] == digest(file), "holdout hash")
        row = read(file)
        ensure(row["source"] == sources[label], "network mismatch")
        d = row["data"]
        verify_actions(net, d, RESERVED, False)
        poses = [e["end_pose"] for e in log if e["name"] == label]
        ensure(
            torch.equal(row["end_pose"], torch.tensor(poses, dtype=torch.float64)),
            "final pose",
        )
        if label == "analytic":
            ref = d
        for key in ("initial", "initial_active", "shaped", "delay_steps"):
            ensure(torch.equal(ref[key], d[key]), "unpaired holdout")
        p.check_candidate(ref, d)
    return dict(
        rounds=rounds,
        rejected_pre_kl=float(trigger),
        rejected_objective=float(obj),
        unique_training_commands=len({tuple(c) for s, c in expected if s}),
        total_episodes=60,
        control_ticks=60 * 290,
        deterministic_ticks=2700 + 3600,
        training_ticks=2700,
        updates=44,
        model_sources=sources,
        hashes={
            str(f.relative_to(ROOT)): digest(f)
            for f in sorted(ROOT.rglob("*"))
            if f.is_file()
            and f.suffix in {".pt", ".jsonl"}
            or (
                f.is_file()
                and f.name
                in {"start.json", "end.json", "run.py", "holdout_eval.py", "audit.py"}
                and "metric_tests" not in f.parts
            )
        },
    )


if __name__ == "__main__":
    summary = audit()
    if sys.argv[1:] == ["--save-local"]:
        write(ROOT / "audit.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
