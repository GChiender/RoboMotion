"""One-time paired evaluation of three frozen networks, 24 deterministic episodes."""

import json
import sys

import torch

from run import (
    ROOT,
    G01,
    SNAP,
    RESERVED,
    private_engine,
    capture,
    ensure,
    write,
    utc,
    digest,
    read,
    eligible,
    validate,
)


def locked_models():
    validate()
    engine = private_engine()
    start = json.loads((ROOT / "start.json").read_text())
    ensure(start["runner_sha256"] == digest(ROOT / "run.py"), "runner changed")
    g02events = [
        json.loads(line) for line in (ROOT / "events.jsonl").read_text().splitlines()
    ]
    saved = {e["file"]: e["sha256"] for e in g02events if e["kind"] == "saved"}
    for name, h in saved.items():
        ensure(digest(SNAP / name) == h, name)
    ensure(
        [(e["passed"], e["updates"]) for e in g02events if e["kind"] == "accepted"][:2]
        == [(1, 18), (2, 36)],
        "incomplete round 2",
    )
    ref = read(SNAP / "baseline.pt")["data"]
    zero = read(SNAP / "behavior-0.pt")["net"]
    ensure(
        not zero["4.weight"].count_nonzero() and not zero["4.bias"].count_nonzero(),
        "nonzero baseline",
    )
    weights = {"analytic": zero}
    sources = {"analytic": saved["behavior-0.pt"]}
    for name, path in [("g01", G01), ("g02", ROOT)]:
        end = json.loads((path / "end.json").read_text())
        candidate = path / "snapshots/candidate-1.pt"
        data = read(candidate)
        (step,) = {int(item["step"]) for item in data["opt"]["state"].values()}
        ensure(
            eligible(end["passed"], step, data.get("approved_for_use") is False), name
        )
        ensure(
            len(data["stats"]) == 18 and all(s[1] <= 0.03 for s in data["stats"]), name
        )
        engine.check_candidate(ref, data["data"])
        weights[name] = data["net"]
        sources[name] = digest(candidate)
    models = {}
    for name, state in weights.items():
        with torch.device("meta"):
            net = engine.policy()
        net.load_state_dict(state, strict=True, assign=True)
        models[name] = net.eval().requires_grad_(False)
    return engine, models, sources


@torch.no_grad()
def evaluate():
    engine, models, sources = locked_models()
    out = ROOT / "holdout"
    out.mkdir(exist_ok=False)
    write(
        out / "start.json",
        dict(
            utc=utc(),
            model_sources=sources,
            commands=RESERVED,
            checkpoint_step=36,
            argv=sys.argv,
            script_sha256=digest(ROOT / "holdout_eval.py"),
        ),
    )
    saved = {}
    with (out / "events.jsonl").open("x", buffering=1) as events:
        before = torch.get_rng_state()
        for label, net in models.items():

            def log(**fields):
                print(
                    json.dumps(dict(utc=utc(), name=label, **fields)),
                    file=events,
                    flush=True,
                )

            data, poses = capture(engine, engine._rollout, net, RESERVED, False, log)
            path = out / (label + ".pt")
            engine._save(path, dict(data=data, end_pose=poses, source=sources[label]))
            saved[label] = digest(path)
            ensure(torch.equal(before, torch.get_rng_state()), "unexpected sampling")
            if label == "analytic":
                baseline = data
                ensure(not data["delta"].count_nonzero(), "nonzero analytic residual")
            else:
                for key in ["initial", "initial_active", "shaped", "delay_steps"]:
                    ensure(torch.equal(data[key], baseline[key]), "unpaired " + key)
            print(label, len(poses), saved[label], flush=True)
    write(
        out / "end.json",
        dict(
            utc=utc(),
            episodes=24,
            deterministic=3600,
            updates=0,
            explore=0,
            sha256=saved,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--compare-fixed-step-36"]:
        evaluate()
    else:
        print("No simulation, checked sources", locked_models()[2])
