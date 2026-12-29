"""Single-use G03 learner, restricted to the frozen CPU simulation and protocol."""

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import traceback

import torch

from group02 import run as g2
from group02.run import digest, ensure, read, utc, write
from kl_rule import proposed_rate

ROOT = Path(__file__).resolve().parent
SNAP = ROOT / "snapshots"
STEPS = ROOT / "steps"
PROTOCOL = ROOT / "实验协议.md"
GROUP = "P30W-Core-v0.2-PPO-G03"
FROZEN = {
    PROTOCOL: "47790f0f9522e3b79423db470013d46547a6b1e221ab31aa8bcbf1c530aef324",
    ROOT.parent
    / "kl_rule.py": "e035201419890dea05ee0086cd9da2024b0b9771b2735ca1e3f58a3fb62e246a",
    ROOT.parent
    / "共享层与停训复核.md": "e172cbe78de359cdc792d9a9e2cb27fe54c7211689a3aad1b85425928191efbc",
    g2.ROOT
    / "audit.json": "b22a4fba5b157d8085156b5d4319bfa340a1c7f67421dc048d0b3ad931c8c184",
    g2.ROOT
    / "compare.py": "dcbe2e0411bae74f1e28804ee0016b4b3ce5d4e321af35a6e66d92226698a606",
}


def validate():
    for file, expected in FROZEN.items():
        ensure(digest(file) == expected, f"changed input: {file.name}")
    for rel, expected in json.loads((g2.ROOT / "audit.json").read_text())[
        "hashes"
    ].items():
        ensure(digest(g2.ROOT / rel) == expected, f"G02 file changed: {rel}")
    manifest = g2.validate()
    ensure(
        g2.proposal["budget"] == dict(rounds=4, training_samples=3600, adam_steps=72),
        "budget drift",
    )
    return manifest


def schedule(round_index, samples, updates, passed):
    rows = g2.commands(round_index)
    ensure(
        (samples, updates, passed)
        == (900 * round_index, 18 * round_index, round_index),
        "wrong training phase",
    )
    ensure(len(rows) == 6 and set(rows).isdisjoint(g2.RESERVED), "leakage")
    return rows


def main_checkpoint(passed, steps, name):
    return name == "candidate-1.pt" and g2.eligible(passed, steps, False)


def claim(path, meta):
    if any(
        (path / name).exists()
        for name in ("snapshots", "steps", "events.jsonl", "end.json")
    ):
        raise FileExistsError("run already present")
    write(path / "start.json", meta)


@torch.no_grad()
def analytic_kl(old, new):
    ensure(
        old.shape == new.shape
        and old.ndim == 2
        and old.shape[1] == 16
        and old.shape[0] > 0,
        "16D paired actions required",
    )
    return float(((old.double() - new.double()) / 0.2).square().sum(dim=1).mean() / 2)


def decision(lr, k, sample_kl, loss, *, full=False):
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    new = proposed_rate(lr, k, sample_kl)
    return lr if full else new


def scalar(x):
    return float(x) if math.isfinite(x) else None


class Session:
    def __init__(self, events):
        self.file = events
        self.engine = g2.private_engine()
        self.counts = dict(episodes=0, explore=0, deterministic=0, passed=0, updates=0)
        torch.manual_seed(self.engine.SEED)
        self.net = self.engine.policy()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.0003)
        self.cycle = -1
        self.stats = []
        self.diag = {}

    def log(self, kind, **kwargs):
        entry = dict(kind=kind, utc=utc(), **self.counts, **kwargs)
        print(json.dumps(entry, allow_nan=False), file=self.file, flush=True)
        if kind in (
            "begin",
            "batch",
            "passed",
            "halted",
            "finished",
            "rate_change",
            "reject",
        ):
            print(entry, flush=True)

    def save(self, path, **data):
        if path.exists():
            raise FileExistsError(path)
        self.engine._save(path, data)
        self.log("saved", file=str(path.relative_to(ROOT)), sha256=digest(path))

    def weights(self):
        return dict(
            net=self.net.state_dict(),
            opt=self.opt.state_dict(),
            rng=torch.get_rng_state(),
        )

    def record(self, **kwargs):
        self.counts["episodes"] += 1
        self.counts["explore" if kwargs["sample"] else "deterministic"] += 150
        self.log("episode", **kwargs)

    def collect(self, rows, sample):
        g2.check_turn(self.counts["episodes"] // 6, sample, self.counts["updates"])
        ensure(self.counts["episodes"] % 6 == 0, "partial batch")
        return g2.capture(
            self.engine, self.engine._rollout, self.net, rows, sample, self.record
        )

    def evaluate_loss(self, frozen, batch, full=False):
        objective, sample = self.engine.loss(self.net, *batch)
        with torch.no_grad():
            obs = batch[0]
            old = frozen(obs)[:, :16]
            current = self.net(obs)[:, :16]
            k = analytic_kl(old, current)
        lr = self.opt.param_groups[0]["lr"]
        self.diag = dict(
            n=len(obs),
            objective=scalar(objective.detach()),
            sample_kl=scalar(sample.detach()),
            analytic_kl=scalar(k),
            lr_before=lr,
            full=full,
        )
        try:
            selected = decision(
                lr, k, float(sample.detach()), float(objective.detach()), full=full
            )
        except FloatingPointError:
            self.log("reject", **self.diag)
            raise
        self.diag["lr_after"] = selected
        return objective, selected

    def optimize(self, data):
        frozen = deepcopy(self.net).requires_grad_(False)
        samples = self.engine._samples(data)
        self.stats = []
        for epoch in range(3):
            order = torch.randperm(900)
            for mb, idx in enumerate(order.split(150)):
                step = self.counts["updates"] + 1
                ensure(
                    step <= 72 and step == self.cycle * 18 + epoch * 6 + mb + 1,
                    "step budget",
                )
                batch = tuple(x[idx] for x in samples)
                objective, lr = self.evaluate_loss(frozen, batch)
                self.opt.zero_grad(set_to_none=True)
                objective.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), 0.5, error_if_nonfinite=True
                )
                self.opt.param_groups[0]["lr"] = lr
                if lr != self.diag["lr_before"]:
                    self.log("rate_change", step=step, **self.diag)
                self.opt.step()
                self.counts["updates"] = step
                self.stats.append((self.diag["objective"], self.diag["sample_kl"]))
                self.save(
                    STEPS / f"{step:03d}.pt",
                    **self.weights(),
                    idx=idx.clone(),
                    gradient_norm=float(norm),
                    diagnostic=self.diag,
                )
                ensure(
                    all(torch.isfinite(v).all() for v in self.net.parameters()),
                    "nonfinite parameters",
                )
                self.log(
                    "update",
                    round=self.cycle + 1,
                    epoch=epoch + 1,
                    mini_batch=mb + 1,
                    gradient_norm=float(norm),
                    **self.diag,
                )
        with torch.no_grad():
            self.evaluate_loss(frozen, samples, full=True)
        self.log("full", round=self.cycle + 1, **self.diag)

    def train(self):
        self.log("begin")
        base, poses = self.collect(self.engine.COMMANDS, False)
        g = read(g2.SNAP / "baseline.pt")["data"]
        ensure(all(torch.equal(g[k], v) for k, v in base.items()), "baseline drift")
        self.save(SNAP / "baseline.pt", data=base, end_pose=poses)
        for i in range(4):
            self.cycle = i
            self.stats = []
            rows = schedule(
                i, self.counts["explore"], self.counts["updates"], self.counts["passed"]
            )
            self.log("batch", speed=rows[-1][0])
            rng = torch.get_rng_state()
            data, poses = self.collect(rows, True)
            if i == 0:
                first = read(g2.SNAP / "behavior-0.pt")
                ensure(
                    torch.equal(rng, first["rng"]) and not self.opt.state,
                    "initial RNG or Adam state mismatch",
                )
                ensure(
                    all(
                        torch.equal(first["net"][k], v)
                        for k, v in self.net.state_dict().items()
                    ),
                    "initial weights",
                )
                ensure(
                    all(torch.equal(first["data"][k], v) for k, v in data.items()),
                    "first training batch differs",
                )
            self.save(
                SNAP / f"behavior-{i}.pt",
                data=data,
                end_pose=poses,
                net=self.net.state_dict(),
                opt=self.opt.state_dict(),
                rng=rng,
            )
            self.optimize(data)
            test, poses = self.collect(self.engine.COMMANDS, False)
            self.engine.check_candidate(base, test)
            self.save(
                SNAP / f"candidate-{i}.pt",
                data=test,
                end_pose=poses,
                **self.weights(),
                stats=self.stats,
                report=self.engine._metrics(test),
            )
            self.counts["passed"] += 1
            self.log("passed", round=i + 1)


def execute():
    manifest = validate()
    meta = dict(
        id=GROUP,
        confirmed="允许",
        scope="G03 自适应学习率，MuJoCo 仿真单组",
        started=utc(),
        schedule=g2.proposal["commands_by_round"],
        budget=g2.proposal["budget"],
        reserved=g2.RESERVED,
        regression=g2.p.COMMANDS,
        manifest=manifest,
        method="capped adaptive KL, no full-batch LR change",
        runner_sha256=digest(Path(__file__)),
        sources={str(k.relative_to(ROOT.parent)): v for k, v in FROZEN.items()},
        argv=sys.argv,
    )
    claim(ROOT, meta)
    SNAP.mkdir(exist_ok=False)
    STEPS.mkdir(exist_ok=False)
    with (ROOT / "events.jsonl").open("x", buffering=1) as f:
        s = Session(f)
        try:
            s.train()
        except BaseException as error:
            s.save(
                SNAP / "halted.pt",
                **s.weights(),
                stats=s.stats,
                cycle=s.cycle,
                approved_for_use=False,
            )
            s.log("halted", reason=str(error))
            write(
                ROOT / "end.json",
                dict(
                    status="halted",
                    finished=utc(),
                    **s.counts,
                    reason=str(error),
                    exception=type(error).__name__,
                    traceback=traceback.format_exc(),
                ),
            )
            if not (
                isinstance(error, FloatingPointError)
                and str(error) == "stop before update"
            ):
                raise
        else:
            s.log("finished")
            write(
                ROOT / "end.json", dict(status="finished", finished=utc(), **s.counts)
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["--execute-approved-g03"]:
        execute()
    else:
        print("Read-only identity check:", validate()["seed"])
