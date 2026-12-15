"""Stress the fixed actor's dependence on measured action history, without a plant or training."""

from pathlib import Path
import csv
import sys
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Tools/p30w_motion"))
from real_bc.train import (  # noqa: E402
    partition,
    physical,
    metrics,
    load,
    digest,
    check,
    SOURCE,
    predict,
    AXES,
)

STEPS = (1, 2, 5, 10, 20)
ACTOR = "aba777ef66f5f33f259c154779bc572bd68b56e41e0d3bfd24543d2d4b8e4a88"


@torch.no_grad()
def rollout(model, history, inputs, start, length):
    h = history[start].reshape(-1, 5, 53).copy()
    check(length > 0, "steps")
    output = None
    for j in range(length):
        if j:
            fresh = inputs[start + j].copy()
            fresh[:, 34:50] = output * 0.25
            h[:, :4] = h[:, 1:].copy()
            h[:, 4] = fresh
        obs = torch.from_numpy(h[:, 4].copy())
        output = model(obs, torch.from_numpy(h.reshape(-1, 265))).numpy()
        check(np.isfinite(output).all(), "nonfinite")
    return physical(output)


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sample = HERE.parent / "task_p30w_rl_data/observations/samples.npz"
    archive = HERE.parent / "task_p30w_real_bc/run"
    check(digest(sample) == SOURCE and digest(archive / "actor.npz") == ACTOR, "source")
    model = load(archive / "actor.npz")
    with np.load(sample, allow_pickle=False) as z:
        d = dict(z)
    _, ids = partition(d)
    with np.load(archive / "dev_predictions.npz", allow_pickle=False) as z:
        check(np.array_equal(ids, z["indices"]), "split")
        check(np.array_equal(physical(predict(model, d, ids)), z["bc"]), "single-step")
    obs = d["actor_obs"]
    h = d["vae_obs"]
    clip = d["clip_id"]
    board = d["target_board_ns"]
    mit = d["mit_measured"]
    truth = np.c_[mit[:, :12, 0], mit[:, 12:, 1]]
    ix = ids[1:][np.diff(clip[ids]) == 0]
    check(np.array_equal(h[ix - 1, 53:], h[ix, :-53]), "overlap")
    check(
        np.allclose(obs[ix, 34:50] * 4, d["action_proxy"][ix - 1], rtol=0, atol=1e-6),
        "previous action",
    )
    ends = ids[clip[ids] == clip[ids - max(STEPS) + 1]]
    check(len(ends) == 961, "common endpoints")
    results = []
    for n in STEPS:
        starts = ends - n + 1
        check(np.all(clip[starts] == clip[ends]), "crossing")
        y = rollout(model, h, obs, starts, n)
        # Previous measured actions after the initial frame must not affect the result.
        altered = obs.copy()
        altered[:, 34:50] = np.nan
        check(np.array_equal(y, rollout(model, h, altered, starts, n)), "teacher leak")
        if n == 1:
            check(
                np.allclose(y, physical(predict(model, d, ends)), atol=1e-6, rtol=0),
                "horizon one",
            )
        baseline = physical(4 * obs[starts, 34:50])
        windows = {
            "all": np.ones(len(ends), dtype=bool),
            "left": clip[ends] == 6,
            "right": clip[ends] == 7,
            "plateau": d["plateau"][ends],
            "transition": ~d["plateau"][ends],
        }
        for region, mask in windows.items():
            for method, estimate in [("predict", y), ("hold", baseline)]:
                s = metrics((estimate - truth[ends])[mask])
                results.append(
                    [
                        n,
                        region,
                        method,
                        s["n"],
                        float(np.median((board[ends] - board[starts - 1])[mask])) / 1e6,
                        s["legs_rad"],
                        s["wheels_rad_s"],
                        *s["axes"],
                    ]
                )
    with (HERE / "feedback.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "steps",
                "window",
                "method",
                "rows",
                "median_ms",
                "legs_rad",
                "wheels_rad_s",
                *AXES,
            ]
        )
        w.writerows(results)
    for r in results:
        if r[1] == "all":
            print(r[:7])


if __name__ == "__main__":
    run()
