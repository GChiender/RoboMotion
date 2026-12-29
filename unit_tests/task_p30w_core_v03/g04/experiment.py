"""P30W G04. One CPU simulation only. Never starts training on import or preflight."""

import importlib.util
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch
from core_v01.__main__ import simulate, experiment
from core_v01.world import World
from core_v02.residual import Residual
from core_v03.continuous import Controller

ROOT = Path(__file__).resolve().parent
HERE = ROOT.parent
PPO = HERE.parent / "task_p30w_core_v02/ppo"
OLD = PPO / "group03"
SNAP = ROOT / "snapshots"
STEPS = ROOT / "steps"
PREFLIGHT = ROOT / "preflight"
sys.path[:0] = [str(HERE), str(PPO)]
import recheck  # noqa: E402
from group02 import run as g2, compare  # noqa: E402
from group03 import experiment as original, replay  # noqa: E402

ANALYTIC_SHA = "6ab41af8e133b44a4f0db75cd414242e0c9ea507b8488167748ee4feffdf9204"
SHORT_SHA = "1931c762db411f5e0d3bfd10eaa01cace3d7b9098eb6c023d77a2cad6d8d6d24"
G03_SHA = "25865924109e1b30e6da762f44b8083b40d0aedef1ac2d8b4a0b1d53683b6c14"
ensure, digest, read, write, utc = g2.ensure, g2.digest, g2.read, g2.write, g2.utc
GROUP = "P30W-Core-v0.3.1-PPO-G04"


def metadata(p):
    return json.loads(p.read_text())


def loaders():
    # Private namespace for G03 functions with the output directories set to G04.
    # validate and claim are always called on their immutable inputs/explicit path.
    spec = importlib.util.spec_from_file_location("_ppo_g04", OLD / "experiment.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    t.ROOT, t.SNAP, t.STEPS, t.GROUP = ROOT, SNAP, STEPS, GROUP
    return t


template = loaders()


class Residual31(Residual, Controller):
    """Use the unchanged G03 residual projection on the V0.3.1 analytic controller."""


def private_engine():
    engine = g2.private_engine()
    engine.Residual = Residual31
    ensure(g2.p.Residual is Residual and engine is not g2.p, "shared learner")
    return engine


def required():
    ensure(digest(OLD / "audit.json") == G03_SHA, "G03 audit changed")
    for name, sha in metadata(OLD / "audit.json")["files"].items():
        ensure(digest(OLD / name) == sha, "G03 changed: " + name)
    replay.verified_inputs()
    frozen = original.validate()
    ensure(
        frozen["seed"] == 17 and frozen["simulation_only"] and g2.p.STEPS == 150,
        "scope",
    )
    ensure(recheck.passed() == ANALYTIC_SHA, "V031 regression")
    path = HERE / "open_loop"
    info = metadata(path / "summary.json")
    ensure(
        digest(path / "summary.json") == SHORT_SHA
        and info["n"] == 65
        and digest(path / "short.npz") == info["sha256"]
        and digest(path / "short.csv") == info["csv_sha256"]
        and digest(HERE / "short.py") == info["script"],
        "MIT replay evidence",
    )
    for i in range(4):
        template.schedule(i, i * 900, i * 18, i)
    ensure(
        len(g2.RESERVED) == len(set(g2.RESERVED)) == 8
        and not set(g2.RESERVED) & set(g2.p.COMMANDS),
        "held out commands",
    )
    paths = [
        ROOT / "实验协议.md",
        ROOT / "experiment.py",
        HERE / "test_g04.py",
        OLD / "experiment.py",
        PPO / "group02/run.py",
        PPO / "group02/compare.py",
        PPO / "kl_rule.py",
        HERE / "recheck.py",
        HERE / "continuity/lock.json",
    ]
    return dict(
        engine=frozen,
        analytic=ANALYTIC_SHA,
        short=SHORT_SHA,
        G03=G03_SHA,
        files={str(p.relative_to(HERE.parent)): digest(p) for p in paths},
    )


def first_match(data, old, spin):
    compare.aligned(data, old)
    ensure(data.keys() == old.keys(), "fields changed")
    if spin:
        for j in (0, 1):
            ensure(
                not torch.equal(data["mit"][j], old["mit"][j]), "V031 spin not applied"
            )
    start = 2 if spin else 0
    for key, v in data.items():
        ensure(torch.equal(v[start:], old[key][start:]), "non-spin differs: " + key)
    ensure(torch.equal(data["raw"], old["raw"]), "changed zero-network sampling")


def identical(a, b):
    ensure(
        a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items()),
        "baseline drift",
    )


def direct(data, pose, rows):
    """Compare neutral residual trajectory to an independent analytic rollout."""
    world = World()
    for j, cmd in enumerate(rows):
        r = simulate(*experiment("custom", cmd, 3.0), controller=Controller())
        np.testing.assert_array_equal(data["mit"][j].numpy(), r["mit"][65:215])
        np.testing.assert_array_equal(data["shaped"][j].numpy(), r["accepted"][65:215])
        state = data["state"][j].numpy()
        for k, cols in (
            ("base", slice(0, 7)),
            ("q", world.qi),
            ("velocity", slice(23, 29)),
            ("dq", 23 + world.vi),
        ):
            np.testing.assert_array_equal(state[:, cols], r[k][66:216])
        np.testing.assert_array_equal(pose[j].numpy(), r["post_final_qpos"][:7])
        np.testing.assert_array_equal(data["stop"][j].numpy(), r["post_final_qvel"][:6])
        ensure(not r["saturation"][-1].any(), "analytical clips")


def zero_check(data, poses, rows, name):
    ensure(
        not any(
            data[k].count_nonzero()
            for k in ("raw", "delta", "saturation", "stop_saturation", "sampled")
        ),
        "nonzero initial residual, clips or exploratory data",
    )
    historical = read(
        original.SNAP / "baseline.pt"
        if name == "six"
        else g2.ROOT / "holdout/analytic.pt"
    )
    first_match(data, historical["data"], name == "six")
    metrics = compare.rows(data, poses, rows)
    summary = compare.summary(metrics)
    ensure(
        summary["stop_ok"] and not (summary["clips"] or summary["stop_clips"]),
        "zero residual checks",
    )
    return dict(summary=summary, metrics=metrics)


def preflight():
    ensure(
        not (ROOT / "start.json").exists() and not PREFLIGHT.exists(), "previous run"
    )
    pins = required()
    output = {}
    store = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        engine = private_engine()
        torch.manual_seed(engine.SEED)
        net = engine.policy()
        prior = torch.get_rng_state()
        for name, rows in (("six", engine.COMMANDS), ("eight", g2.RESERVED)):
            entries = []
            data, poses = g2.capture(
                engine, engine._rollout, net, rows, False, lambda **e: entries.append(e)
            )
            ensure(torch.equal(torch.get_rng_state(), prior), "randomized evaluation")
            direct(data, poses, rows)
            output[name] = zero_check(data, poses, rows, name)
            store[name] = dict(data=data, end_pose=poses)
            ensure(len(entries) == len(rows), "missing trajectory")
            print(name, output[name]["summary"], flush=True)
    ensure(pins == required(), "input changed")
    PREFLIGHT.mkdir(exist_ok=False)
    for name, obj in store.items():
        engine._save(PREFLIGHT / (name + ".pt"), obj)
    write(
        PREFLIGHT / "receipt.json",
        dict(
            end=utc(),
            inputs=pins,
            deterministic=2100,
            analytic_comparisons=14,
            explore=0,
            updates=0,
            output=output,
            hashes={p.name: digest(p) for p in PREFLIGHT.glob("*.pt")},
        ),
    )
    print("zero residual certified", digest(PREFLIGHT / "receipt.json"))


def gate():
    pins = required()
    receipt = metadata(PREFLIGHT / "receipt.json")
    ensure(
        receipt["inputs"] == pins
        and receipt["explore"] == receipt["updates"] == 0
        and receipt["deterministic"] == 2100
        and receipt["analytic_comparisons"] == 14,
        "preflight missing",
    )
    for key, rows in (("six", g2.p.COMMANDS), ("eight", g2.RESERVED)):
        file = PREFLIGHT / (key + ".pt")
        ensure(digest(file) == receipt["hashes"][file.name], "preflight changed")
        d = read(file)
        ensure(
            zero_check(d["data"], d["end_pose"], rows, key) == receipt["output"][key],
            "precheck scores",
        )
    test = ROOT / "gate.log"
    ensure(
        test.read_text().rstrip().endswith("OK") and "Ran 42 tests" in test.read_text(),
        "G04 unit tests",
    )
    return dict(
        prerequisites=pins, zero=digest(PREFLIGHT / "receipt.json"), tests=digest(test)
    )


class Session(template.Session):
    def __init__(self, events):
        super().__init__(events)
        self.engine.Residual = Residual31

    def train(self):
        self.log("begin")
        base, poses = self.collect(self.engine.COMMANDS, False)
        checked = read(PREFLIGHT / "six.pt")
        identical(base, checked["data"])
        ensure(torch.equal(poses, checked["end_pose"]), "end pose drift")
        self.save(SNAP / "baseline.pt", data=base, end_pose=poses)
        for i in range(4):
            self.cycle = i
            self.stats = []
            rows = template.schedule(
                i, self.counts["explore"], self.counts["updates"], self.counts["passed"]
            )
            self.log("batch", speed=rows[-1][0])
            rng = torch.get_rng_state()
            data, poses = self.collect(rows, True)
            if i == 0:
                first = read(original.SNAP / "behavior-0.pt")
                ensure(
                    torch.equal(rng, first["rng"]) and not self.opt.state,
                    "Adam or RNG changed",
                )
                identical(self.net.state_dict(), first["net"])
                first_match(data, first["data"], True)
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
    ensure(not (ROOT / "start.json").exists(), "G04 already claimed")
    info = gate()
    template.claim(
        ROOT,
        dict(
            id=GROUP,
            utc=utc(),
            scope="G04 离线研究，限 CPU MuJoCo 残差 PPO",
            confirmation="下一阶段优先解决步频、轮速分配和关节相位差异，再开展 G04 训练",
            schedule=g2.proposal["commands_by_round"],
            budget=g2.proposal["budget"],
            reserved=g2.RESERVED,
            regression=g2.p.COMMANDS,
            manifest=info,
            argv=sys.argv,
        ),
    )
    SNAP.mkdir(exist_ok=False)
    STEPS.mkdir(exist_ok=False)
    with (ROOT / "events.jsonl").open("x", buffering=1) as f:
        session = Session(f)
        try:
            session.train()
        except BaseException as error:
            session.save(
                SNAP / "halted.pt",
                **session.weights(),
                stats=session.stats,
                cycle=session.cycle,
                approved_for_use=False,
            )
            session.log("halted", reason=str(error))
            write(
                ROOT / "end.json",
                dict(
                    status="halted",
                    finished=utc(),
                    **session.counts,
                    reason=str(error),
                    exception=type(error).__name__,
                    traceback=traceback.format_exc(),
                    approved_for_use=False,
                ),
            )
            if not (
                isinstance(error, FloatingPointError)
                and str(error) == "stop before update"
            ):
                raise
        else:
            session.log("finished")
            write(
                ROOT / "end.json",
                dict(
                    status="finished",
                    finished=utc(),
                    **session.counts,
                    approved_for_use=False,
                ),
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["--execute-approved-g04"]:
        execute()
    elif sys.argv[1:] == ["--zero"]:
        preflight()
    elif sys.argv[1:] == ["--check"]:
        print(gate())
    else:
        print("Read-only", GROUP, required()["analytic"])
