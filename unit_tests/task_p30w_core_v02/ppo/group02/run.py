"""One-shot G02 MuJoCo runner. Frozen G01 PPO, schedule and logging only."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.optim.optimizer import (
    register_optimizer_step_pre_hook,
    register_optimizer_step_post_hook,
)
from core_v02 import residual_ppo as p


ROOT = Path(__file__).resolve().parent
G01 = ROOT.parent / "group01"
PLAN = ROOT.parent / "G01复核与G02拟议分组.json"
SPEC = ROOT.parent / "PPO论文依据与分组方案.md"
SNAP = ROOT / "snapshots"
GROUP = "P30W-Core-v0.2-PPO-G02"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def ensure(valid, what):
    if not valid:
        raise ValueError(what)


ensure(
    digest(PLAN) == "856f171bb2ad143e5092c96f98447f1f6004c8dad2a906d58d30def976c84f6e",
    "unrecognized plan",
)
proposal = json.loads(PLAN.read_text())["proposal_only"]
RESERVED = tuple(map(tuple, proposal["excluded_from_training"]))


def commands(i):
    ensure(0 <= i < 4, "outside approved group")
    return tuple(map(tuple, proposal["commands_by_round"][i]))


def private_engine():
    spec = importlib.util.spec_from_file_location("core_v02._g02_frozen", p.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


@contextmanager
def command_scope(engine, rows):
    previous = engine.COMMANDS
    try:
        engine.COMMANDS = rows
        yield
    finally:
        engine.COMMANDS = previous


def check_turn(prior, sample, updates):
    ensure(
        0 <= prior <= 8 and bool(prior % 2) == sample and updates == 18 * (prior // 2),
        "wrong rollout phase or budget",
    )
    return True


def eligible(passed, step, halted):
    return 2 <= passed <= 4 and step == 36 and not halted


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def validate():
    ensure(
        digest(SPEC)
        == "84a478472a149e24dacf600a97757c03d6407a65025574e0353d479e5f0aaa0b",
        "protocol changed",
    )
    index = G01 / "audit.json"
    ensure(
        digest(index)
        == "b04ef3d361ebdd951f0deb295952b9af4d635319cf2b422f678c99d0cd921dc2",
        "G01 index changed",
    )
    audit = json.loads(index.read_text())
    for label, folder in (("material", G01), ("snapshots", G01 / "snapshots")):
        for file, h in audit[label].items():
            ensure(digest(folder / file) == h, file)
    frozen = json.loads((G01 / "start.json").read_text())["manifest"]
    ensure(
        json.loads(json.dumps(p._manifest())) == frozen,
        "plant, controller, PPO or runtime mismatch",
    )
    ensure(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "CPU only")
    return frozen


def capture(engine, original, net, rows, sample, record):
    """Record the actual final pose after braking. Never step the world from this hook."""
    poses = []

    def observe(frame, kind, arg):
        if (
            kind == "return"
            and frame.f_code is engine.episode.__wrapped__.__code__
            and arg is not None
        ):
            local = frame.f_locals
            pose = local["world"].data.qpos[:7].copy().tolist()
            poses.append(pose)
            record(sample=sample, command=local["command"], end_pose=pose)

    old = sys.getprofile()
    with command_scope(engine, rows):
        try:
            sys.setprofile(observe)
            batch = original(net, sample=sample)
        finally:
            sys.setprofile(old)
    ensure(
        len(poses) == len(rows) and batch["raw"].shape == (len(rows), 150, 16),
        "incomplete rollout",
    )
    ensure((batch["sampled"] == sample).all(), "incorrect sampling mode")
    ensure(
        torch.equal(
            batch["observation"][:, :, -3:],
            torch.tensor(rows, dtype=batch["observation"].dtype)[:, None, :].expand(
                -1, 150, -1
            ),
        ),
        "unexpected command",
    )
    ensure(
        not batch["truncated"].any()
        and batch["terminated"][:, -1].all()
        and int(batch["terminated"].sum()) == len(rows),
        "termination",
    )
    return batch, torch.tensor(poses, dtype=torch.float64)


def execute():
    frozen = validate()
    engine = private_engine()
    ensure(not SNAP.exists() and not (ROOT / "end.json").exists(), "prior run exists")
    write(
        ROOT / "start.json",
        dict(
            id=GROUP,
            started=utc(),
            confirmation="同意",
            scope="仅行进转弯速度分档，4轮，3600个新样本，72次更新，12种训练命令及8种留出命令。仅仿真。",
            budget=proposal["budget"],
            schedule=proposal["commands_by_round"],
            reserved=RESERVED,
            regression=p.COMMANDS,
            manifest=frozen,
            runner_sha256=digest(Path(__file__)),
            plan_sha256=digest(PLAN),
            spec_sha256=digest(SPEC),
            argv=sys.argv,
        ),
    )
    counts = dict(episodes=0, explore=0, deterministic=0, updates=0, passed=0)
    events = (ROOT / "events.jsonl").open("x", buffering=1)

    def event(kind, **kwargs):
        entry = dict(utc=utc(), kind=kind, **counts, **kwargs)
        print(json.dumps(entry), file=events, flush=True)
        if kind in ("begin", "accepted", "halted", "finished", "training_batch"):
            print(entry, flush=True)

    original, old_loss, save, check = (
        engine._rollout,
        engine.loss,
        engine._save,
        engine.check_candidate,
    )

    def episode(**kw):
        counts["episodes"] += 1
        counts["explore" if kw["sample"] else "deterministic"] += 150
        event("episode", **kw)

    def rollout(net, *, sample):
        prior = counts["episodes"] // 6
        check_turn(prior, sample, counts["updates"])
        ensure(counts["episodes"] == prior * 6, "partial turn")
        rows = commands(prior // 2) if sample else p.COMMANDS
        if sample:
            ensure(
                counts["passed"] == prior // 2 and set(rows).isdisjoint(RESERVED),
                "leak or unaccepted round",
            )
            event("training_batch", speed=rows[4][0])
        batch, _ = capture(engine, original, net, rows, sample, episode)
        return batch

    def checked(base, test):
        check(base, test)
        counts["passed"] += 1
        event("accepted")

    def measured(net, obs, *args):
        objective, kl = old_loss(net, obs, *args)
        event(
            "loss",
            n=len(obs),
            objective=float(objective.detach()),
            kl=float(kl.detach()),
        )
        return objective, kl

    def snapshot(path, data):
        if path.name == "behavior-0.pt":
            g = read(G01 / "snapshots/behavior-0.pt")
            ensure(
                not data["opt"]["state"]
                and torch.equal(data["rng"], g["rng"])
                and all(torch.equal(x, g["net"][k]) for k, x in data["net"].items()),
                "initial policy/RNG drift",
            )
            ensure(
                torch.equal(data["data"]["raw"], g["data"]["raw"]),
                "first-round raw noise mismatch",
            )
        if path.name == "baseline.pt":
            original_data = read(G01 / "snapshots/baseline.pt")["data"]
            ensure(
                all(torch.equal(v, original_data[k]) for k, v in data["data"].items()),
                "baseline drift",
            )
        save(path, data)
        event("saved", file=path.name, sha256=digest(path))

    def before_step(opt, args, kwargs):
        ensure(
            counts["updates"] < 72
            and counts["updates"] < counts["explore"] // 900 * 18,
            "update budget",
        )
        ensure(len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == 0.0003, "lr")

    def after_step(opt, args, kwargs):
        counts["updates"] += 1
        event("update", adam_step=int(next(iter(opt.state.values()))["step"]))

    engine._rollout = rollout
    engine.check_candidate = checked
    engine.loss = measured
    engine._save = snapshot
    pre = register_optimizer_step_pre_hook(before_step)
    post = register_optimizer_step_post_hook(after_step)
    event("begin")
    try:
        engine.train(SNAP)
    except BaseException as error:
        tb = error.__traceback__
        while tb and tb.tb_frame.f_code is not engine.train.__code__:
            tb = tb.tb_next
        loc = tb.tb_frame.f_locals if tb else {}
        if "net" in loc and "opt" in loc and SNAP.is_dir():
            snapshot(
                SNAP / "halted.pt",
                dict(
                    net=loc["net"].state_dict(),
                    opt=loc["opt"].state_dict(),
                    rng=torch.get_rng_state(),
                    stats=loc.get("stats", []),
                    cycle=loc.get("cycle", -1),
                    approved_for_use=False,
                ),
            )
        event("halted", reason=str(error))
        write(
            ROOT / "end.json",
            dict(
                status="halted",
                finished=utc(),
                **counts,
                reason=str(error),
                exception=type(error).__name__,
                traceback=traceback.format_exc(),
            ),
        )
        if not (isinstance(error, FloatingPointError) and "KL stop" in str(error)):
            raise
    else:
        event("finished")
        write(ROOT / "end.json", dict(status="finished", finished=utc(), **counts))
    finally:
        pre.remove()
        post.remove()
        events.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--execute-approved-g02"]:
        execute()
    else:
        print("G02: frozen-schedule validation only", validate()["seed"])
