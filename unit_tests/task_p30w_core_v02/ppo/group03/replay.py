"""One deterministic G03 replay, fixed at the second accepted checkpoint."""

import json
import sys
import torch
from group02 import compare
from group02.run import digest, ensure, read, utc, write
from group03 import experiment as train

ROOT = train.ROOT
g2 = train.g2
REPLAY = ROOT / "regression8"


def verified_inputs():
    train.validate()
    for file, sha in {
        "start.json": "d22f0022e879fdf1d3b8f02d242fdd0ea3c186aceb94ac24c77588dce9650ddc",
        "events.jsonl": "743d03a58dd8bb959cc99c5e6ac143da6c714ac36a5e6f4da0ec91e8e949704e",
        "end.json": "4ebd4d464b1757e0320c035be87a79960dc888a57cf9273e8aa234cfcbb7a5d4",
    }.items():
        ensure(digest(ROOT / file) == sha, f"{file} changed")
    start = json.loads((ROOT / "start.json").read_text())
    end = json.loads((ROOT / "end.json").read_text())
    events = [json.loads(s) for s in (ROOT / "events.jsonl").read_text().splitlines()]
    ensure(start["runner_sha256"] == digest(ROOT / "experiment.py"), "runner changed")
    ensure(start["schedule"] == g2.proposal["commands_by_round"], "training commands")
    ensure(tuple(map(tuple, start["reserved"])) == g2.RESERVED, "regression commands")
    saved = [e for e in events if e["kind"] == "saved"]
    ensure(len(saved) == len({e["file"] for e in saved}), "duplicate save")
    for s in saved:
        ensure(digest(ROOT / s["file"]) == s["sha256"], s["file"])
    ensure(
        [e["updates"] for e in events if e["kind"] == "passed"]
        == list(range(18, 18 * end["passed"] + 1, 18)),
        "accepted rounds mismatch",
    )
    return events, end


def checkpoint():
    events, end = verified_inputs()
    path = train.SNAP / "candidate-1.pt"
    ensure(
        end["passed"] >= 2
        and any(
            e.get("file") == "snapshots/candidate-1.pt" and e["updates"] == 36
            for e in events
        ),
        "missing accepted step 36",
    )
    saved = read(path)
    (step,) = {int(s["step"]) for s in saved["opt"]["state"].values()}
    ensure(
        train.main_checkpoint(end["passed"], step, path.name),
        "not the preregistered checkpoint",
    )
    engine = g2.private_engine()
    base = read(train.SNAP / "baseline.pt")["data"]
    engine.check_candidate(base, saved["data"])
    with torch.device("meta"):
        policy = engine.policy()
    policy.load_state_dict(saved["net"], strict=True, assign=True)
    ref = read(g2.ROOT / "holdout/analytic.pt")
    control = read(g2.ROOT / "holdout/g02.pt")
    compare.aligned(control["data"], ref["data"])
    ensure(not ref["data"]["delta"].count_nonzero(), "nonzero reference")
    for source, expected in [(ref, "behavior-0.pt"), (control, "candidate-1.pt")]:
        ensure(source["source"] == digest(g2.SNAP / expected), "wrong control source")
        compare.rows(source["data"], source["end_pose"], g2.RESERVED)
    return engine, policy.eval().requires_grad_(False), ref["data"], digest(path)


@torch.no_grad()
def execute():
    engine, net, ref, model_sha = checkpoint()
    REPLAY.mkdir(exist_ok=False)
    write(
        REPLAY / "start.json",
        dict(
            utc=utc(),
            commands=g2.RESERVED,
            source=model_sha,
            step=36,
            controls={
                name: digest(g2.ROOT / f"holdout/{name}.pt")
                for name in ("analytic", "g02")
            },
            script_sha256=digest(ROOT / "replay.py"),
            argv=sys.argv,
        ),
    )
    with (REPLAY / "events.jsonl").open("x", buffering=1) as log:

        def record(**row):
            print(
                json.dumps(dict(utc=utc(), **row), allow_nan=False),
                file=log,
                flush=True,
            )

        before = torch.get_rng_state()
        data, poses = g2.capture(
            engine, engine._rollout, net, g2.RESERVED, False, record
        )
    target = REPLAY / "g03.pt"
    engine._save(target, dict(data=data, end_pose=poses, source=model_sha))
    ensure(
        torch.equal(before, torch.get_rng_state()), "randomness in deterministic run"
    )
    compare.aligned(data, ref)
    compare.rows(data, poses, g2.RESERVED)
    engine.check_candidate(ref, data)
    write(
        REPLAY / "end.json",
        dict(
            utc=utc(),
            paired=True,
            episodes=8,
            deterministic=1200,
            updates=0,
            explore=0,
            sha256=digest(target),
        ),
    )
    print(
        "Fixed step 36 verified: eight deterministic episodes paired to G02 and analytic reference"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--run-step-36-once"]:
        execute()
    else:
        print("No simulation. Checkpoint:", checkpoint()[3])
