"""One fixed offline trial for the archived P30W spin. No deployment or board interface."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn

SEED = 20261213
EPOCHS = 100
BATCH = 128
SOURCE = "28309e380d2f3ebd413cc873566f9ba3870ec4e11097aa5f69f819546a66d9a6"
AXES = [
    f"{leg}_{kind}_joint"
    for kind in ("hip", "thigh", "calf", "foot")
    for leg in ("FL", "FR", "RL", "RR")
]
BASE = np.array([-0.05, 0.05, -0.05, 0.05] + [0.82] * 4 + [-1.60] * 4 + [0.0] * 4)
SCALE = np.array([0.25] * 12 + [5.0] * 4)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def physical(a):
    return np.asarray(a, dtype=np.float64) * SCALE + BASE


def partition(d):
    clip = d["clip_id"]
    check(
        np.array_equal(clip, np.repeat([4, 5, 6, 7], [504, 517, 499, 500])),
        "unexpected spin clips",
    )
    check(d["axis_names"].tolist() == AXES, "joint order")
    for key, width in [
        ("actor_obs", 53),
        ("vae_obs", 265),
        ("action_proxy", 16),
        ("onnx_active_prediction", 16),
    ]:
        a = d[key]
        check(a.shape == (2020, width) and np.isfinite(a).all(), key)
    check(
        np.array_equal(d["actor_obs"], d["vae_obs"][:, -53:]),
        "history does not end with current frame",
    )
    t = d["target_board_ns"]
    h = d["history_target_ns"]
    check(np.array_equal(h[:, -1], t) and (np.diff(t) > 0).all(), "board clock")
    check(np.max(np.abs(np.diff(h, axis=1) - 20000000)) <= 1000000, "history step")
    for k in ["state", "imu", "cmd", "previous_mit"]:
        a = d[f"history_{k}_ns"]
        check(
            (a < h).all() and np.array_equal(a[:, -1], d[f"{k}_board_ns"]),
            "causality " + k,
        )
    for start in np.flatnonzero(np.diff(clip)) + 1:
        check(
            min(
                d[f"history_{k}_ns"][start].min()
                for k in ["state", "imu", "cmd", "previous_mit"]
            )
            > t[start - 1],
            "overlapping clips",
        )
    y = d["mit_measured"]
    check(
        np.allclose(
            physical(d["action_proxy"]),
            np.c_[y[:, :12, 0], y[:, 12:, 1]],
            rtol=0,
            atol=1e-6,
        ),
        "action units",
    )
    return np.flatnonzero(clip <= 5), np.flatnonzero(clip >= 6)


class Actor(nn.Module):
    """Deterministic 16-vector mean in proxy units. No distribution, critic or optimizer state."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(265))
        self.register_buffer("scale", torch.ones(265))
        self.register_buffer("delta_std", torch.ones(16))
        self.net = nn.Sequential(
            nn.Linear(265, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, actor_obs, vae_obs):
        if (
            actor_obs.ndim != 2
            or actor_obs.shape[1] != 53
            or vae_obs.shape != (len(actor_obs), 265)
        ):
            raise ValueError("expected [N,53] and [N,265]")
        x = torch.cat((vae_obs[:, :-53], actor_obs), dim=1)
        return 4 * actor_obs[:, 34:50] + self.delta_std * self.net(
            (x - self.center) / self.scale
        )


def initial(d, a):
    torch.manual_seed(SEED)
    model = Actor()
    history = torch.from_numpy(d["vae_obs"][a])
    model.center.copy_(history.mean(0))
    model.scale.copy_(history.std(0, unbiased=False).clamp_min(0.03))
    delta = (
        torch.from_numpy(d["action_proxy"][a]).float()
        - history[:, 34 - 53 : 50 - 53] * 4
    )
    model.delta_std.copy_(delta.std(0, unbiased=False).clamp_min(0.02))
    return model


def fit(d, a):
    model = initial(d, a)
    x, h, y = [
        torch.from_numpy(d[k][a]).float()
        for k in ("actor_obs", "vae_obs", "action_proxy")
    ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0001
    )
    gen = torch.Generator().manual_seed(SEED)
    curve = []
    for epoch in range(EPOCHS):
        total = 0.0
        for j in torch.randperm(len(x), generator=gen).split(BATCH):
            loss = (((model(x[j], h[j]) - y[j]) / model.delta_std) ** 2).mean()
            check(torch.isfinite(loss).item(), "nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(j)
        curve.append((epoch + 1, optimizer.param_groups[0]["lr"], total / len(x)))
        schedule.step()
    return model.eval(), curve


def save(model, p):
    np.savez_compressed(
        p, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    )


def load(p):
    model = Actor()
    with np.load(p, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    check(
        all(torch.isfinite(t).all() for t in model.state_dict().values()),
        "nonfinite weights",
    )
    return model.eval()


def groups(d, ids):
    clip = d["clip_id"][ids]
    steady = d["plateau"][ids]
    masks = {
        "all": np.ones(len(ids), dtype=bool),
        "plateau": steady,
        "transition": ~steady,
    }
    for i in np.unique(clip):
        masks[f"{i:02d}"] = clip == i
        masks[f"{i:02d}_plateau"] = (clip == i) & steady
        masks[f"{i:02d}_transition"] = (clip == i) & ~steady
    return masks


def metrics(err):
    check(
        err.ndim == 2 and err.shape[1] == 16 and len(err) and np.isfinite(err).all(),
        "invalid errors",
    )
    sq = err**2
    return dict(
        n=len(err),
        legs_rad=float(np.sqrt(np.mean(sq[:, :12]))),
        wheels_rad_s=float(np.sqrt(np.mean(sq[:, 12:]))),
        axes=np.sqrt(np.mean(sq, axis=0)).tolist(),
    )


def table(path, header, rows):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def predict(model, d, ids):
    return model(
        torch.from_numpy(d["actor_obs"][ids]), torch.from_numpy(d["vae_obs"][ids])
    ).numpy()


def run(source, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(digest(source) == SOURCE, "unrecognized archive")
    with np.load(source, allow_pickle=False) as z:
        d = dict(z)
    a, b = partition(d)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "split.npz",
        train_indices=a,
        dev_indices=b,
        train_ns=d["target_board_ns"][a],
        dev_ns=d["target_board_ns"][b],
    )
    model, curve = fit(d, a)
    save(model, out / "actor.npz")
    table(out / "loss.csv", ["epoch", "lr", "mean_standardized_mse"], curve)
    restored = load(out / "actor.npz")
    scores = {}
    rows = []
    for label, ids in [("train", a), ("dev", b)]:
        proxy = predict(restored, d, ids)
        check(np.array_equal(proxy, predict(model, d, ids)), "reload changed output")
        mit = d["mit_measured"][ids]
        target = np.c_[mit[:, :12, 0], mit[:, 12:, 1]]
        pred = dict(
            bc=physical(proxy),
            hold=physical(4 * d["actor_obs"][ids, 34:50]),
            factory=d["onnx_active_prediction"][ids],
        )
        if label == "dev":
            np.savez_compressed(
                out / "dev_predictions.npz",
                indices=ids,
                board_ns=d["target_board_ns"][ids],
                clip_id=d["clip_id"][ids],
                plateau=d["plateau"][ids],
                target=target,
                axis_names=d["axis_names"],
                **pred,
            )
        scores[label] = {}
        for group, m in groups(d, ids).items():
            report = {k: metrics((v - target)[m]) for k, v in pred.items()}
            scores[label][group] = report
            for name, r in report.items():
                rows.append(
                    [
                        label,
                        group,
                        name,
                        r["n"],
                        r["legs_rad"],
                        r["wheels_rad_s"],
                        *r["axes"],
                    ]
                )
    table(
        out / "errors.csv",
        ["split", "window", "method", "n", "legs_rad", "wheels_rad_s", *AXES],
        rows,
    )
    write(out / "metrics.json", scores)
    write(
        out / "run.json",
        dict(
            trial="P30W-spin-real-bc-v1",
            sample_hash=SOURCE,
            script_hash=digest(Path(__file__)),
            capture=str(d["capture_id"]),
            train_clips=[4, 5],
            dev_clips=[6, 7],
            observations=[53, 265],
            output=16,
            axis_names=AXES,
            init="scratch",
            epochs=EPOCHS,
            batch=BATCH,
            seed=SEED,
            optimizer="AdamW",
            lr=0.002,
            lr_min=0.0001,
            weight_decay=0.01,
            normalization_floor=[0.03, 0.02],
            loss="standardized action residual MSE",
            torch=torch.__version__,
            python=platform.python_version(),
            numpy=np.__version__,
            device="cpu",
            promoted=False,
            ppo_updates=0,
            hashes={q.name: digest(q) for q in sorted(out.iterdir())},
        ),
    )
    for group, methods in scores["dev"].items():
        print(
            group,
            methods["bc"]["n"],
            *[
                f"{k} {r['legs_rad']:.6f} {r['wheels_rad_s']:.6f}"
                for k, r in methods.items()
            ],
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.source, args.out)


if __name__ == "__main__":
    main()
