"""Audit G04 from stored tensors. No learner, optimizer, or on-policy resampling."""

from pathlib import Path
import json
import sys
import torch

from . import experiment as run
from .experiment import (
    ROOT,
    SNAP,
    STEPS,
    PREFLIGHT,
    g2,
    compare,
    read,
    write,
    digest,
    utc,
    metadata,
    ensure,
)
from group03 import audit as a

PINS = {
    "end.json": "e03ca34ee796fcf84be6682660811a0fe03e1f0ca1293125e1995fe350a8a482",
    "start.json": "5585be3b01cf50a9d249d69a00d22d67f495b80978f87d00876e870bc2edb264",
    "events.jsonl": "2d9d5078440a98c0dc5141e36ba1c4ed1f2ddb93818c14c07c747da4f399a161",
}
EIGHT = ROOT / "regression8"


def ledger():
    for name, expected in PINS.items():
        ensure(digest(ROOT / name) == expected, name)
    meta = metadata(ROOT / "start.json")
    end = metadata(ROOT / "end.json")
    ensure(
        meta["manifest"] == run.gate() and meta["id"] == run.GROUP, "unverified group"
    )
    ensure(
        meta["budget"] == g2.proposal["budget"]
        and meta["schedule"] == g2.proposal["commands_by_round"],
        "schedule",
    )
    ensure(
        tuple(map(tuple, meta["reserved"])) == g2.RESERVED
        and tuple(map(tuple, meta["regression"])) == g2.p.COMMANDS,
        "eval scope",
    )
    events = list(map(json.loads, (ROOT / "events.jsonl").read_text().splitlines()))
    saved = [e for e in events if e["kind"] == "saved"]
    names = {str(f.relative_to(ROOT)) for d in (STEPS, SNAP) for f in d.iterdir()}
    ensure(
        len(saved) == len(names) and {e["file"] for e in saved} == names,
        "artifact list",
    )
    for e in saved:
        ensure(digest(ROOT / e["file"]) == e["sha256"], e["file"])
    ensure(
        end["status"] == "halted"
        and not end["approved_for_use"]
        and end["reason"] == "stop before update",
        "terminal",
    )
    ensure(
        (
            end["explore"],
            end["passed"],
            end["updates"],
            end["deterministic"],
            end["episodes"],
        )
        == (2700, 2, 47, 2700, 36),
        "count",
    )
    ensure(
        events[-1]["kind"] == "halted"
        and [e["updates"] for e in events if e["kind"] == "passed"] == [18, 36],
        "rounds",
    )
    ensure(
        [e["updates"] for e in events if e["kind"] == "update"] == list(range(1, 48)),
        "step ledger",
    )
    ensure(
        not (STEPS / "048.pt").exists() and not (SNAP / "candidate-2.pt").exists(),
        "unaccepted update",
    )
    return events, end


def selected(events, end):
    path = SNAP / "candidate-1.pt"
    ensure(
        any(
            e.get("file") == "snapshots/candidate-1.pt" and e["updates"] == 36
            for e in events
        ),
        "main checkpoint absent",
    )
    d = read(path)
    (step,) = {int(s["step"]) for s in d["opt"]["state"].values()}
    ensure(
        run.template.main_checkpoint(end["passed"], step, path.name), "wrong checkpoint"
    )
    g2.p.check_candidate(read(SNAP / "baseline.pt")["data"], d["data"])
    return path


def rate(lr, k):
    if k > 0.02:
        return max(0.00001, lr / 1.5)
    if 0 < k < 0.005:
        return min(0.0003, lr * 1.5)
    return lr


def allowed(status, improved, regression_ok):
    return status == "finished" and improved and regression_ok


def contributions(sample, idx):
    total = sample.double().sum()
    ensure(
        total > 0 and len(idx) == len(sample) and idx.min() >= 0 and idx.max() < 900,
        "interval",
    )
    k = idx // 150
    ordered = sample.double().sort(descending=True).values
    return dict(
        counts=k.bincount(minlength=6).tolist(),
        sample_by_command=[
            float(sample[k == i].double().sum() / len(sample)) for i in range(6)
        ],
        top_share=[float(ordered[:n].sum() / total) for n in (1, 5, 10)],
        maximum=float(ordered[0]),
    )


def verify_sample_pack(data):
    # Reconstruct discounted TD advantages with the terminal reward and no bootstrap.
    v = data["value"].float()
    td = (
        data["reward"] + 0.99 * torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], 1) - v
    )
    adv = td.clone()
    for i in range(148, -1, -1):
        adv[:, i] += (0.99 * 0.95) * adv[:, i + 1]
    normal = (adv - adv.mean()) / adv.std(correction=0).clamp_min(1e-8)
    samples = g2.p._samples(data)
    for actual, expected in zip(
        samples,
        [data["observation"], data["raw"], data["old_logp"].float(), normal, adv + v],
        strict=True,
    ):
        ensure(torch.equal(actual, expected.flatten(0, 1)), "sample pack")
    return samples


@torch.enable_grad()
def verify():
    initial = torch.get_rng_state()
    events, end = ledger()

    def by(k):
        return [e for e in events if e["kind"] == k]

    ensure(len(by("reject")) == 1 and len(by("full")) == 2, "missing stop record")
    expected = [
        (flag, list(c))
        for i in range(3)
        for flag in (False, True)
        for c in (g2.commands(i) if flag else g2.p.COMMANDS)
    ]
    ep = by("episode")
    ensure([(e["sample"], e["command"]) for e in ep] == expected, "wrong rollout")
    files = [
        "baseline.pt",
        "behavior-0.pt",
        "candidate-0.pt",
        "behavior-1.pt",
        "candidate-1.pt",
        "behavior-2.pt",
    ]
    for j, name in enumerate(files):
        pose = read(SNAP / name)["end_pose"]
        reported = torch.tensor(
            [e["end_pose"] for e in ep[j * 6 : j * 6 + 6]], dtype=torch.double
        )
        ensure(torch.equal(pose, reported), "end pose")
    reference = read(SNAP / "baseline.pt")["data"]
    run.identical(reference, read(PREFLIGHT / "six.pt")["data"])
    continuation = read(SNAP / "behavior-0.pt")
    a.check_data(a.network(continuation["net"]), reference, g2.p.COMMANDS, False)
    profiles = []
    changes = []
    schedule = []
    step = 0
    lr = 0.0003
    worst = 0.0
    for i in range(3):
        before = read(SNAP / f"behavior-{i}.pt")
        old = read(run.original.SNAP / f"behavior-{i}.pt")
        ensure(torch.equal(before["rng"], old["rng"]), "not paired with G03 RNG")
        if i == 0:
            a.identical(old, before)
            run.first_match(before["data"], old["data"], True)
        else:
            a.identical(read(SNAP / f"candidate-{i - 1}.pt"), before)
        actor = a.network(before["net"])
        data = before["data"]
        a.check_data(actor, data, g2.commands(i), True)
        random = a.restore_generator(before, actor)
        samples = verify_sample_pack(data)
        current = before
        for j in range(18):
            if j % 6 == 0:
                order = torch.randperm(900, generator=random)
            idx = a.partition(order)[j % 6]
            mini = tuple(v[idx] for v in samples)
            net = a.network(current["net"])
            obj, div = g2.p.loss(net, *mini)
            sample, gaussian = a.get_terms(actor, net, mini)
            sample_kl = float(sample.mean())
            analytic = float(gaussian.mean())
            denied = sample_kl > 0.03
            entry = by("reject")[0] if denied else by("update")[step]
            ensure(
                float(obj.detach()) == entry["objective"] and torch.isfinite(obj),
                "loss",
            )
            ensure(
                float(div.detach()) == sample_kl == entry["sample_kl"]
                and abs(analytic - entry["analytic_kl"]) < 1.0e-12,
                "KL",
            )
            ensure(
                lr == entry["lr_before"] and entry["n"] == 150 and not entry["full"],
                "rate history",
            )
            if denied:
                ensure(
                    entry["updates"] == step == 47 and i == 2 and j == 11,
                    "unexpected stop",
                )
                tail = contributions(sample, idx)
                tail.update(
                    analytic_by_axis=(
                        (
                            actor(mini[0])[:, :16].double()
                            - net(mini[0])[:, :16].double()
                        )
                        .detach()
                        .square()
                        .mean(0)
                        / (0.08)
                    ).tolist(),
                    idx=idx.tolist(),
                )
                ensure(
                    abs(sum(tail["analytic_by_axis"]) - analytic) < 1.0e-11, "axis KL"
                )
                break
            selected_lr = rate(lr, analytic)
            ensure(selected_lr == entry["lr_after"], "learning rate")
            if selected_lr != lr:
                changes.append(step + 1)
            lr = selected_lr
            step += 1
            after = read(STEPS / f"{step:03d}.pt")
            ensure(
                torch.equal(idx, after["idx"])
                and torch.equal(after["rng"], random.get_state()),
                "wrong sample order",
            )
            grad, norm = a.gradients(net, obj)
            ensure(
                norm == entry["gradient_norm"] == after["gradient_norm"],
                "gradient norm",
            )
            worst = max(worst, a.adam_check(current, after, grad, step, lr))
            current = after
            schedule.append(
                dict(
                    step=step,
                    epoch=j // 6 + 1,
                    mini=j % 6 + 1,
                    round=i + 1,
                    sample_kl=sample_kl,
                    analytic_kl=analytic,
                    lr=lr,
                )
            )
        result = read(SNAP / (f"candidate-{i}.pt" if i < 2 else "halted.pt"))
        a.identical(current, result)
        post = a.network(result["net"])
        profile = a.profile(actor, post, samples, order)
        profile.update(
            round=i + 1,
            commands=g2.commands(i),
            drive_clips=data["saturation"].sum((0, 1)).tolist(),
            brake_clips=data["stop_saturation"].sum(0).tolist(),
        )
        if i < 2:
            e = by("full")[i]
            ensure(
                e["lr_after"] == e["lr_before"] == lr
                and e["sample_kl"] == profile["full"]["sample_kl"] <= 0.03
                and abs(e["analytic_kl"] - profile["full"]["analytic_kl"]) < 1e-11,
                "round end",
            )
            a.check_data(post, result["data"], g2.p.COMMANDS, False)
            g2.p.check_candidate(reference, result["data"])
            compare.aligned(result["data"], reference)
        else:
            ensure(
                not result["approved_for_use"]
                and profile["frozen_minibatches"][5]["sample_kl"]
                == by("reject")[0]["sample_kl"],
                "denied block",
            )
        profiles.append(profile)
    ensure(changes == [e["step"] for e in by("rate_change")], "rate changes")
    ensure(step == end["updates"] == len(list(STEPS.glob("*.pt"))), "step count")
    ensure(torch.equal(initial, torch.get_rng_state()), "global RNG changed")
    return dict(
        pins=PINS,
        verified_steps=step,
        verified_samples=2700,
        updates_recomputed=0,
        rate_changes=changes,
        max_abs_adam_identity_error=worst,
        rates=schedule,
        profiles=profiles,
        rejected=by("reject")[0],
        rejected_profile=tail,
        source=digest(Path(__file__)),
        checkpoint=digest(selected(events, end)),
    )


@torch.no_grad()
def evaluate_once():
    ensure(not EIGHT.exists(), "G04 evaluation already exists")
    info = verify()
    path = selected(*ledger())
    ensure(
        metadata(ROOT / "audit_final.json") == json.loads(json.dumps(info)),
        "examined inputs drifted",
    )
    engine = run.private_engine()
    model = a.network(read(path)["net"]).eval().requires_grad_(False)
    prior = torch.get_rng_state()
    EIGHT.mkdir(exist_ok=False)
    write(
        EIGHT / "start.json",
        dict(
            start=utc(),
            source=info["checkpoint"],
            script=info["source"],
            step=36,
            commands=g2.RESERVED,
        ),
    )
    history = []
    data, poses = g2.capture(
        engine,
        engine._rollout,
        model,
        g2.RESERVED,
        False,
        lambda **row: history.append(row),
    )
    f = EIGHT / "g04.pt"
    engine._save(f, dict(data=data, end_pose=poses, source=info["checkpoint"]))
    ensure(torch.equal(prior, torch.get_rng_state()), "stochastic evaluation")
    a.check_data(model, data, g2.RESERVED, False)
    baseline = read(PREFLIGHT / "eight.pt")["data"]
    compare.aligned(data, baseline)
    summary = compare.summary(compare.rows(data, poses, g2.RESERVED))
    write(
        EIGHT / "end.json",
        dict(
            finished=utc(),
            history=history,
            sha256=digest(f),
            deterministic=1200,
            explore=0,
            updates=0,
            summary=summary,
        ),
    )
    print(summary)
    engine.check_candidate(baseline, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--score-step36-once"]:
        evaluate_once()
    elif sys.argv[1:] == ["--save-audit"]:
        evidence = verify()
        print(
            evidence["verified_steps"],
            evidence["max_abs_adam_identity_error"],
            evidence["rejected"]["sample_kl"],
        )
        write(ROOT / "audit_final.json", evidence)
    else:
        ensure(
            metadata(ROOT / "audit_final.json") == json.loads(json.dumps(verify())),
            "audit mismatch",
        )
        print("G04 evidence matches")
