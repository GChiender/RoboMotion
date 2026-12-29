"""Recompute the recorded G03 steps without an optimizer or simulator."""

import json
import math
import sys
import torch

from group02.run import ensure, digest, read, write
from group03.experiment import ROOT, SNAP, STEPS, g2
from group03.replay import verified_inputs, REPLAY


def divergence(old, new, raw, logp):
    # Independent cross-check via the log likelihood and fixed raw standard deviation.
    diff = torch.distributions.Normal(new, 0.2).log_prob(raw).sum(-1) - logp
    analytic = (new.double() - old.double()).square().sum(-1) / (2 * 0.2**2)
    return diff.exp() - 1 - diff, analytic


def partition(order):
    ensure(torch.equal(order.sort().values, torch.arange(900)), "incomplete order")
    return order.split(150)


def adam_check(previous, following, gradient, step, lr):
    """Verify the moment identities and actual parameter delta. No optimizer step."""
    (group,) = following["opt"]["param_groups"]
    ensure(
        group["lr"] == lr
        and group["betas"] == (0.9, 0.999)
        and group["eps"] == 1e-8
        and not group["weight_decay"]
        and not group["amsgrad"]
        and not group["maximize"],
        "optimizer drift",
    )
    mx = 0.0
    for key, j, grad in zip(previous["net"], group["params"], gradient, strict=True):
        cur = following["opt"]["state"][j]
        past = previous["opt"]["state"].get(j, {})
        ensure(
            int(cur["step"]) == step and int(past.get("step", 0)) == step - 1,
            "Adam step index",
        )
        m, v = cur["exp_avg"], cur["exp_avg_sq"]
        torch.testing.assert_close(
            m.double(),
            0.9 * past.get("exp_avg", 0.0) + 0.1 * grad.double(),
            rtol=1e-5,
            atol=1e-8,
        )
        torch.testing.assert_close(
            v.double(),
            0.999 * past.get("exp_avg_sq", 0.0) + 0.001 * grad.double().square(),
            rtol=1e-5,
            atol=1e-10,
        )
        change = (
            lr
            * (m.double() / (1 - 0.9**step))
            / ((v.double() / (1 - 0.999**step)).sqrt() + 1e-8)
        )
        expected = previous["net"][key].double() - change
        actual = following["net"][key].double()
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-8)
        mx = max(mx, float((actual - expected).abs().max()))
    return mx


def identical(before, after):
    ensure(
        all(torch.equal(v, after["net"][key]) for key, v in before["net"].items()),
        "weights changed",
    )
    ensure(
        before["opt"]["param_groups"] == after["opt"]["param_groups"],
        "optimizer config",
    )
    for key, v in before["opt"]["state"].items():
        ensure(
            all(torch.equal(z, after["opt"]["state"][key][k]) for k, z in v.items()),
            "optimizer state",
        )
    ensure(torch.equal(before["rng"], after["rng"]), "RNG mismatch")


def network(state):
    with torch.device("meta"):
        model = g2.p.policy()
    model.load_state_dict(state, strict=True, assign=True)
    return model


@torch.no_grad()
def check_data(model, data, commands, sample):
    ensure(
        (data["sampled"] == sample).all()
        and all(torch.isfinite(t).all() for t in data.values()),
        "invalid data",
    )
    ensure(
        torch.equal(
            data["terminated"], (torch.arange(150) == 149).expand(len(commands), 150)
        )
        and not data["truncated"].any(),
        "incomplete",
    )
    ensure(
        torch.equal(data["reward"], -data["costs"].sum(-1).float()), "reward mismatch"
    )
    ensure(
        torch.equal(
            data["observation"][:, :, -3:],
            torch.tensor(commands)[:, None, :].expand(-1, 150, -1),
        ),
        "command mismatch",
    )
    dist, v = g2.p.distribution(model, data["observation"])
    torch.testing.assert_close(
        dist.log_prob(data["raw"]), data["old_logp"].float(), atol=1e-4, rtol=0
    )
    torch.testing.assert_close(v, data["value"].float(), atol=1e-4, rtol=0)
    if not sample:
        torch.testing.assert_close(dist.mean, data["raw"], atol=1e-5, rtol=0)


@torch.no_grad()
def restore_generator(before, behavior):
    g = torch.Generator().set_state(before["rng"])
    d = before["data"]
    for obs, raw in zip(
        d["observation"].reshape(-1, 265), d["raw"].reshape(-1, 16), strict=True
    ):
        expected = torch.normal(
            behavior(obs)[:16], torch.full_like(raw, 0.2), generator=g
        )
        ensure(torch.equal(expected, raw), "exploration mismatch")
    return g


def get_terms(behavior, model, batch):
    with torch.no_grad():
        old = behavior(batch[0])[:, :16]
        new = model(batch[0])[:, :16]
        return divergence(old, new, batch[1], batch[2])


def gradients(model, objective):
    grads = torch.autograd.grad(objective, tuple(model.parameters()))
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in grads])
    )
    coeff = min(1.0, 0.5 / (norm + 1e-6))
    return [g * coeff for g in grads], float(norm)


def ratio_stats(ratio):
    ensure(
        ratio.numel() and (ratio > 0).all() and torch.isfinite(ratio).all(),
        "invalid ratio",
    )
    below, above = int((ratio < 0.8).sum()), int((ratio > 1.2).sum())
    return dict(
        below=below,
        above=above,
        outside=below + above,
        minimum=float(ratio.min()),
        maximum=float(ratio.max()),
    )


@torch.no_grad()
def profile(bnet, post, samples, order):
    def report(idx):
        group = tuple(x[idx] for x in samples)
        s, a = get_terms(bnet, post, group)
        dist, _ = g2.p.distribution(post, group[0])
        log_ratio = dist.log_prob(group[1]) - group[2]
        ratio = log_ratio.exp()
        ensure(torch.equal(ratio - 1 - log_ratio, s), "ratio mismatch")
        return dict(
            n=len(idx),
            ratio=ratio_stats(ratio),
            sample_kl=float(s.mean()),
            analytic_kl=float(a.mean()),
            counts=torch.bincount(idx // 150, minlength=6).tolist(),
        )

    return dict(
        full=report(torch.arange(900)),
        frozen_minibatches=[report(i) for i in partition(order)],
        per_command=[report(i) for i in torch.arange(900).split(150)],
    )


def verify():
    initial_rng = torch.get_rng_state()
    events, end = verified_inputs()

    def by(kind):
        return [e for e in events if e["kind"] == kind]

    ensure(
        (
            end["status"],
            end["passed"],
            end["explore"],
            end["deterministic"],
            end["updates"],
        )
        == ("halted", 2, 2700, 2700, 47),
        "ledger mismatch",
    )
    ensure([e["updates"] for e in by("update")] == list(range(1, 48)), "skipped step")
    ensure(
        len(by("reject")) == 1
        and len(by("full")) == 2
        and len(by("episode")) == 36
        and len(by("saved")) == 54,
        "log incomplete",
    )
    baseline = read(SNAP / "baseline.pt")["data"]
    original = read(g2.SNAP / "baseline.pt")["data"]
    ensure(
        all(torch.equal(original[k], v) for k, v in baseline.items()),
        "different reference",
    )
    expected_events = [
        (sample, list(cmd))
        for i in range(3)
        for sample in (False, True)
        for cmd in (g2.commands(i) if sample else g2.p.COMMANDS)
    ]
    ensure(
        [(e["sample"], e["command"]) for e in by("episode")] == expected_events,
        "wrong episodes",
    )
    control = [
        e
        for e in map(json.loads, (g2.ROOT / "events.jsonl").read_text().splitlines())
        if e["kind"] == "loss" and e["n"] == 150
    ]
    schedules = []
    profiles = []
    updates = 0
    lr = 0.0003
    worst = 0.0
    for i in range(3):
        before = read(SNAP / f"behavior-{i}.pt")
        paired = read(g2.SNAP / f"behavior-{i}.pt")
        ensure(torch.equal(before["rng"], paired["rng"]), "unmatched random states")
        if i < 2:
            identical(paired, before)
            ensure(
                all(
                    torch.equal(before["data"][k], v) for k, v in paired["data"].items()
                ),
                "first two training batches",
            )
        if i > 0:
            identical(read(SNAP / f"candidate-{i - 1}.pt"), before)
        bnet = network(before["net"])
        data = before["data"]
        check_data(bnet, data, g2.commands(i), True)
        generator = restore_generator(before, bnet)
        samples = g2.p._samples(data)
        post = before
        for j in range(18 if i < 2 else 12):
            if j % 6 == 0:
                order = torch.randperm(900, generator=generator)
            idx = partition(order)[j % 6]
            mini = tuple(x[idx] for x in samples)
            current = network(post["net"])
            objective, k = g2.p.loss(current, *mini)
            approx, analytic = get_terms(bnet, current, mini)
            sample_kl = float(k.detach())
            gauss = float(analytic.mean())
            denied = i == 2 and j == 11
            entry = by("reject")[0] if denied else by("update")[updates]
            ensure(
                math.isfinite(float(objective.detach()))
                and float(objective.detach()) == entry["objective"],
                "loss",
            )
            ensure(
                entry["lr_before"] == lr
                and sample_kl == entry["sample_kl"] == float(approx.mean()),
                "sample KL or rate",
            )
            ensure(abs(gauss - entry["analytic_kl"]) < 1e-12, "Gaussian KL")
            ensure((sample_kl > 0.03) == denied, "stopping threshold")
            if updates < 31:
                ensure(
                    sample_kl == control[updates]["kl"]
                    and entry["objective"] == control[updates]["objective"],
                    "G02 diverged before intervention",
                )
            if denied:
                ensure(entry["updates"] == 47, "stop step")
                break
            newlr = (
                max(0.00001, lr / 1.5)
                if gauss > 0.02
                else (min(0.0003, lr * 1.5) if 0 < gauss < 0.005 else lr)
            )
            ensure(newlr == entry["lr_after"], "scheduler mismatch")
            updates += 1
            current_step = read(STEPS / f"{updates:03d}.pt")
            ensure(
                torch.equal(current_step["idx"], idx)
                and torch.equal(current_step["rng"], generator.get_state()),
                "mini-batch order",
            )
            grads, norm = gradients(current, objective)
            ensure(
                norm == entry["gradient_norm"] == current_step["gradient_norm"],
                "norm mismatch",
            )
            worst = max(worst, adam_check(post, current_step, grads, updates, newlr))
            lr = newlr
            post = current_step
            schedules.append(
                dict(
                    step=updates,
                    round=i + 1,
                    sample_kl=sample_kl,
                    analytic_kl=gauss,
                    lr=lr,
                )
            )
        candidate = read(SNAP / (f"candidate-{i}.pt" if i < 2 else "halted.pt"))
        identical(post, candidate)
        after = network(candidate["net"])
        result = profile(bnet, after, samples, order)
        result.update(
            round=i + 1,
            speed=g2.commands(i)[-1][0],
            exploration_clips=(
                data["saturation"].sum((0, 1)) + data["stop_saturation"].sum(0)
            ).tolist(),
        )
        if i < 2:
            e = by("full")[i]
            ensure(
                e["lr_before"] == e["lr_after"] == lr
                and e["sample_kl"] == result["full"]["sample_kl"] <= 0.03,
                "round close",
            )
            check_data(after, candidate["data"], g2.p.COMMANDS, False)
            g2.p.check_candidate(baseline, candidate["data"])
        else:
            ensure(candidate["approved_for_use"] is False, "invalid terminal state")
        profiles.append(result)
    ensure(updates == end["updates"] == len(list(STEPS.glob("*.pt"))), "steps")
    for path in (
        g2.ROOT / "holdout/analytic.pt",
        g2.ROOT / "holdout/g02.pt",
        REPLAY / "g03.pt",
    ):
        model_file = {
            "analytic.pt": g2.SNAP / "behavior-0.pt",
            "g02.pt": g2.SNAP / "candidate-1.pt",
            "g03.pt": SNAP / "candidate-1.pt",
        }[path.name]
        saved = read(path)
        ensure(saved["source"] == digest(model_file), "wrong source")
        check_data(network(read(model_file)["net"]), saved["data"], g2.RESERVED, False)
    ensure(torch.equal(initial_rng, torch.get_rng_state()), "global RNG modified")
    return dict(
        verified_steps=updates,
        max_abs_adam_identity_error=worst,
        profiles=profiles,
        rejected=by("reject")[0],
        rates=schedules,
        first_schedule_change=by("rate_change")[0]["step"],
        files={
            str(f.relative_to(ROOT)): digest(f)
            for f in [
                ROOT / "experiment.py",
                ROOT / "events.jsonl",
                ROOT / "end.json",
                ROOT / "start.json",
                ROOT / "replay.py",
                ROOT / "audit.py",
                *sorted(REPLAY.iterdir()),
            ]
        },
    )


if __name__ == "__main__":
    result = verify()
    if sys.argv[1:] == ["--save-local"]:
        write(ROOT / "audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
