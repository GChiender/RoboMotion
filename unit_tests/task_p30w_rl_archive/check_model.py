"""Offline read-only P30W audit. Print JSON to stdout. Never import the trainer."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "task_p30w_real_bc/run"
SAMPLES = HERE.parent / "task_p30w_rl_data/observations/samples.npz"
BASE = np.array([-0.05, 0.05, -0.05, 0.05] + [0.82] * 4 + [-1.6] * 4 + [0.0] * 4)
GAIN = np.array([0.25] * 12 + [5.0] * 4)
equal = np.testing.assert_array_equal


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected):
    equal(sha(path), expected)
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def active(m):
    return np.concatenate((m[..., :12, 0], m[..., 12:, 1]), axis=-1)


def yaw(request):
    """10 ms pure yaw filter with per-clip zero initial state, no future commands."""
    v = acc = 0.0
    for u in request:
        goal = 1.3 * float(u)
        gap = goal - v
        sign = 1.0 if gap >= acc * abs(acc) / 60 else -1.0
        peak = math.sqrt(max(0.0, 0.5 * acc**2 + 30 * sign * gap))
        if peak > 10:
            raise ValueError("acceleration-limited profile outside this capture")
        ramp = max(0.0, (peak - sign * acc) / 30)
        if ramp + peak / 30 <= 0.01:
            v, acc = goal, 0.0
        else:
            dt = min(0.01, ramp)
            for jerk, h in ((30 * sign, dt), (-30 * sign, 0.01 - dt)):
                v += h * acc + 0.5 * jerk * h * h
                acc += jerk * h
        yield v


def raw_check(d, path):
    """Validate the full 5-frame history, including context before each first row."""
    r = read(path, str(d["source_sha256"]))
    order = [list(r["joint_names"]).index(n) for n in d["axis_names"]]
    equal(r["target_fields"][:6], d["mit_fields"])
    it = d["target_index"][:, None] + np.arange(-40, 1, 10)
    clocks = r["target_board_ns"]
    t = clocks[it]
    equal(t, d["history_target_ns"])
    equal(clocks[it - 1], d["history_previous_mit_ns"])
    equal(r["target"][it[:, -1]][:, order, :6], d["mit_measured"])
    before = r["target"][it - 1][:, :, order]
    equal(active(before), active(r["target"][it - 10][:, :, order]))
    equal(before[:, :, 12:, 4], 3.0)
    inputs = {}
    for k, offset in (("state", 1), ("imu", 2), ("cmd", 1)):
        stamps = r[k + "_board_ns"]
        idx = stamps.searchsorted(t) - offset
        equal(stamps[idx], d["history_" + k + "_ns"])
        equal(idx[:, -1], d[k + "_index"])
        inputs[k] = r[k][idx]
    state, imu, cmd = (inputs[k] for k in ("state", "imu", "cmd"))
    equal(cmd[:, -1], d["arbiter_measured"])
    q = imu[..., 6:10]
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    down = -np.stack(
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1
    )
    filtered = np.empty_like(t, dtype=float)
    for clip in (4, 5, 6, 7):
        rows = it[d["clip_id"] == clip]
        start = clocks.searchsorted(
            r["turn_command_board_ns"][clip - 4, 0] - 200_000_000
        )
        start += (rows.min() - start) % 5
        stamps = clocks[start : rows.max() + 1 : 5]
        commands = r["cmd"][r["cmd_board_ns"].searchsorted(stamps) - 1]
        equal(commands[:, :2], 0.0)
        equal(commands[0, 2], 0.0)
        filtered[d["clip_id"] == clip] = np.array(list(yaw(commands[:, 2])))[
            (rows - start) // 5
        ]
    equal(filtered[:, -1], d["filtered_yaw_estimate"])
    features = np.concatenate(
        [
            imu[..., 3:6] * 0.25,
            down,
            state[:, :, order[:12], 0] - BASE[:12],
            state[:, :, order, 1] * 0.05,
            (active(before) - BASE) / GAIN * 0.25,
            cmd[..., :2],
            filtered[..., None],
        ],
        axis=-1,
    )
    equal(features.astype(np.float32).reshape(-1, 265), d["vae_obs"])
    return dict(
        source_sha256=str(d["source_sha256"]),
        exact_history_shape=list(features.shape),
        previous_mit_equals_previous_update=True,
        yaw_exact_from_causal_commands=True,
    )


@torch.inference_mode()
def audit(raw):
    torch.set_num_threads(1)
    meta = json.loads((RUN / "run.json").read_text())
    d = read(SAMPLES, meta["sample_hash"])
    files = meta["hashes"]
    split = read(RUN / "split.npz", files["split.npz"])
    equal(d["clip_id"], np.repeat([4, 5, 6, 7], [504, 517, 499, 500]))
    equal(
        d["axis_names"],
        [
            f"{leg}_{part}_joint"
            for part in ("hip", "thigh", "calf", "foot")
            for leg in ("FL", "FR", "RL", "RR")
        ],
    )
    train, dev = np.arange(1021), np.arange(1021, 2020)
    t = d["target_board_ns"]
    for name, ids in (("train", train), ("dev", dev)):
        equal(ids, split[name + "_indices"])
        equal(t[ids], split[name + "_ns"])
    equal(np.diff(t) > 0, True)
    h = d["history_target_ns"]
    equal(h[:, -1], t)
    equal(np.abs(np.diff(h, axis=1) - 20_000_000) <= 1_000_000, True)
    ages, earliest = {}, t.copy()
    for k in ("state", "imu", "cmd", "previous_mit"):
        times = d["history_" + k + "_ns"]
        equal(times[:, -1], d[k + "_board_ns"])
        equal(times < h, True)
        ages[k] = int((h[dev] - times[dev]).min())
        earliest = np.minimum(earliest, times.min(axis=1))
    spans = [np.flatnonzero(d["clip_id"] == i) for i in (4, 5, 6, 7)]
    gaps = [int(earliest[b].min() - t[a].max()) for a, b in zip(spans, spans[1:])]
    equal(np.array(gaps) > 0, True)
    obs, hist = d["actor_obs"], d["vae_obs"]
    equal(obs, hist[:, -53:])
    equal(d["action_proxy"] * GAIN + BASE, active(d["mit_measured"]))
    for ids in spans:
        equal(hist[ids[1:], :-53], hist[ids[:-1], 53:])
        equal(4 * obs[ids[1:], 34:50], d["action_proxy"][ids[:-1]].astype(np.float32))
    raw_result = raw_check(d, raw) if raw else None

    weights = read(RUN / "actor.npz", files["actor.npz"])
    w = {k: torch.from_numpy(v) for k, v in weights.items()}
    tr = torch.from_numpy(hist[train])
    delta = torch.from_numpy(d["action_proxy"][train]).float() - 4 * tr[:, -19:-3]
    equal(w["center"].numpy(), tr.mean(0).numpy())
    equal(w["scale"].numpy(), tr.std(0, unbiased=False).clamp_min(0.03).numpy())
    equal(w["delta_std"].numpy(), delta.std(0, unbiased=False).clamp_min(0.02).numpy())
    # Only observations and numeric checkpoint tensors are used for the forward pass.
    x = torch.from_numpy(hist[dev])
    y = (x - w["center"]) / w["scale"]
    for n in ("0", "2", "4"):
        y = F.linear(y, w["net." + n + ".weight"], w["net." + n + ".bias"])
        if n != "4":
            y = F.silu(y)
    proxy = (x[:, -19:-3] * 4 + y * w["delta_std"]).numpy()
    output = proxy.astype(float) * GAIN + BASE
    equal(output.shape, (999, 16))
    equal(np.isfinite(output), True)
    pred = read(RUN / "dev_predictions.npz", files["dev_predictions.npz"])
    target = active(d["mit_measured"][dev])
    for key, value in dict(
        indices=dev,
        board_ns=t[dev],
        axis_names=d["axis_names"],
        clip_id=d["clip_id"][dev],
        plateau=d["plateau"][dev],
        target=target,
    ).items():
        equal(pred[key], value)
    diff = np.abs(output - pred["bc"])
    equal(output, pred["bc"])
    err2 = (output - target) ** 2
    return dict(
        status="PASS",
        audit_sha256=sha(Path(__file__)),
        sample_sha256=meta["sample_hash"],
        hashes={k: files[k] for k in ("actor.npz", "dev_predictions.npz", "split.npz")},
        torch=torch.__version__,
        numpy=np.__version__,
        train_rows=len(train),
        dev_rows=len(dev),
        dev_non_hits_included=int((~d["hit"][dev]).sum()),
        gap_before_dev_ns=gaps[1],
        gaps_between_clips_ns=gaps,
        dev_min_age_ns=ages,
        training_only_normalizers_match=True,
        raw_check=raw_result,
        recovered_values=int(output.size),
        max_abs_vs_stored=float(diff.max()),
        legs_rmse_rad=float(np.sqrt(err2[:, :12].mean())),
        wheels_rmse_rad_s=float(np.sqrt(err2[:, 12:].mean())),
        limits=[
            "same-session development rows",
            "MIT-derived clock and walking-mode selection",
            "teacher-forced previous actions",
            "no closed-loop or independent validation",
            "no PPO",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw",
        type=Path,
        help="Optional original-frequency capture for full history reconstruction",
    )
    print(json.dumps(audit(parser.parse_args().raw), indent=2, allow_nan=False))
