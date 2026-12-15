"""Offline P30W policy-input examples from four measured spins. No training or actuation."""

from pathlib import Path
import json
import sys
from tempfile import NamedTemporaryFile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "Tools/p30w_motion"))
from s2r_cycle import policy_rebuild as rb  # noqa:E402

EX = (Path.home() / 'Workspace/RoboDog/实验')
KEY = "手动双向三圈_20261212T100859Z"
SOURCE = EX / "P30W_动作整理" / KEY / "主操作段_原频率.npz"
ARCHIVE = EX / "P30W_仿真训练" / KEY / "原厂策略闭环/周期复核/指令重建"
FROZEN = "7124246fecf8a11b5c0f88e4f4a6c6816c5ceba1fbb46efc3826dfe9ce7b9863"


def features(raw, pair, params):
    """Use event time solely as the inference clock. No current target in features."""
    c = rb.clip(raw, pair)
    idx, t, order = c["ids"], c["t"], c["order"]
    actor = rb.Driver("zero").walk
    assert list(raw["joint_names"][order]) == list(actor.names)
    sj = rb.prior(raw["state_board_ns"], t, params["state_skip"], 6 * rb.MS)
    ig = rb.prior(raw["imu_board_ns"], t, params["imu_skip"], 16 * rb.MS)
    sc = rb.prior(raw["cmd_board_ns"], c["steps"], 0, 50 * rb.MS)
    assert params["cmd_skip"] == 0
    ci = sc[c["at"]]
    state, gyro, down, dx, dg = rb.inputs(raw, c, params)
    assert np.array_equal(state, raw["state"][sj][:, order])
    assert np.array_equal(gyro, raw["imu"][ig, 3:6])
    assert np.array_equal(dg, t - raw["imu_board_ns"][ig])
    assert np.array_equal(dx, t - raw["state_board_ns"][sj])
    assert np.all(state[:, :, 6] == 0) and np.all(raw["cmd"][sc, :2] == 0)
    prev = np.stack([actor.previous_action(m) for m in c["previous"]])
    # Current observed targets are used as labels only. Inverse of active MIT fields.
    proxy = np.stack([actor.previous_action(m) for m in c["actual"]])
    shaped = rb.profile(raw["cmd"][sc, 2])[c["at"]]
    local = np.column_stack(
        (
            gyro * 0.25,
            down,
            state[:, :12, 0] - actor.q0[:12],
            (state[:, :, 1] - actor._mit[:, 1]) * 0.05,
            prev * 0.25,
            np.zeros((len(t), 2)),
            shaped,
        )
    )
    obs = np.clip(local, -actor._obs_limit, actor._obs_limit).astype(np.float32)
    intervals = np.flatnonzero(np.diff(c["walk"])).reshape(2, 2) + 1
    chosen = np.concatenate([np.arange(lo + 5, hi) for lo, hi in intervals])
    segment = np.concatenate(
        [np.full(hi - lo - 5, 4 + pair * 2 + k) for k, (lo, hi) in enumerate(intervals)]
    )
    hist = chosen[:, None] + np.arange(-4, 1)
    assert np.all(c["walk"][hist]) and np.all(c["walk"][hist - 1])
    assert np.all(idx[hist] - idx[hist - 1] == 10)
    assert np.array_equal(prev[hist], proxy[hist - 1])
    x = dict(
        clip_id=segment,
        target_index=idx[chosen],
        state_index=sj[chosen],
        imu_index=ig[chosen],
        cmd_index=ci[chosen],
        actor_obs=obs[chosen],
        vae_obs=obs[hist].reshape(len(chosen), -1),
        action_proxy=proxy[chosen],
        mit_measured=c["actual"][chosen],
        arbiter_measured=raw["cmd"][ci[chosen]],
        filtered_yaw_estimate=shaped[chosen],
        plateau=abs(shaped[chosen]) == rb.SCALE,
    )
    for key, stamps in dict(
        target=t,
        previous_mit=raw["target_board_ns"][idx - 1],
        cmd=raw["cmd_board_ns"][ci],
        state=raw["state_board_ns"][sj],
        imu=raw["imu_board_ns"][ig],
    ).items():
        x[key + "_board_ns"] = stamps[chosen]
        x["history_" + key + "_ns"] = stamps[hist]
        if key != "target":
            assert np.all(stamps[hist] < t[hist])
    assert np.all(np.diff(t[hist], axis=1) > 0)
    return x, actor, t, shaped, chosen


def reconstruct(raw, pair, params):
    x, actor, t, shaped, chosen = features(raw, pair, params)
    # Independent API check against the existing deployment wrapper and archived event clock.
    y = np.array(
        [
            actor._session.run(
                ["actions"], {"actor_obs": a[None, :], "vae_obs": b[None, :]}
            )[0][0]
            for a, b in zip(x["actor_obs"], x["vae_obs"], strict=True)
        ],
        dtype=np.float64,
    )
    pred = np.clip(y, -actor._action_limit, actor._action_limit)
    pred[:, :12] = actor.q0[:12] + actor._pos_scale * pred[:, :12]
    pred[:, 12:] = actor._mit[12:, 1] + actor._vel_scale * pred[:, 12:]
    old = ARCHIVE / ("first.npz", "second.npz")[pair]
    with np.load(old, allow_pickle=False) as z:
        np.testing.assert_array_equal(t, z["t_ns"])
        np.testing.assert_array_equal(shaped, z["filtered_yaw"])
        np.testing.assert_array_equal(x["mit_measured"], z["actual"][chosen])
        np.testing.assert_array_equal(pred, rb.active(z["teacher"][chosen]))
    e = np.abs(pred - rb.active(x["mit_measured"]))
    x["hit"] = (e[:, :12].max(1) <= 1e-6) & (e[:, 12:].max(1) <= 1e-5)
    x["onnx_active_prediction"] = pred
    return x


def main():
    freeze = ARCHIVE / "frozen.json"
    assert rb.sha(freeze) == FROZEN and rb.sha(SOURCE) == rb.RAW
    cfg = json.loads(freeze.read_text())
    assert cfg["source"]["models"] == rb.HASHES and cfg["source"]["sha256"] == rb.RAW
    for script in [
        Path(rb.__file__),
        rb.BENCH / "policy/turn_driver.py",
        rb.BENCH / "interactive/policy_input.py",
    ]:
        assert rb.sha(script) == cfg["source"]["scripts"][script.name]
    session = json.loads((EX / "P30W_运动采集" / KEY / "session.json").read_text())
    assert session["source_kind"] == "real" and session["device"] == "P30W-C0-HW0D3"
    with np.load(SOURCE, allow_pickle=False) as src:
        raw = dict(src)
    batches = [reconstruct(raw, pair, cfg["selected"]) for pair in range(2)]
    x = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    x.update(
        axis_names=np.asarray(rb.Driver().walk.names),
        source_sha256=np.asarray(rb.RAW),
        capture_id=np.asarray(session["capture_id"]),
        mit_fields=raw["target_fields"][:6],
    )
    target = HERE / "samples.npz"
    with NamedTemporaryFile(dir=HERE, suffix=".npz", delete=False) as f:
        np.savez_compressed(f, **x)
    temp = Path(f.name)
    with np.load(temp, allow_pickle=False) as data:
        for k, a in x.items():
            if a.dtype.kind in "fi":
                assert np.isfinite(a).all()
            np.testing.assert_array_equal(data[k], a)
    temp.replace(target)
    stats = {}
    for clip in range(4, 8):
        mask = x["clip_id"] == clip
        stats[clip] = {}
        for key, keep in [
            ("all", mask),
            ("plateau", mask & x["plateau"]),
            ("transition", mask & ~x["plateau"]),
        ]:
            d = np.abs(
                x["onnx_active_prediction"][keep] - rb.active(x["mit_measured"][keep])
            )
            stats[clip][key] = dict(
                n=int(keep.sum()),
                hits=int(x["hit"][keep].sum()),
                leg_max_rad=float(d[:, :12].max()),
                wheel_max_rad_s=float(d[:, 12:].max()),
            )
    summary = dict(
        source=str(SOURCE),
        source_hash=rb.RAW,
        capture_id=session["capture_id"],
        frozen_sha256=FROZEN,
        params=cfg["selected"],
        policy_hash=rb.HASHES,
        teacher_hash={a: rb.sha(ARCHIVE / (a + ".npz")) for a in ["first", "second"]},
        archive=str(ARCHIVE),
        sample_sha256=rb.sha(target),
        script_sha256=rb.sha(__file__),
        n=len(x["actor_obs"]),
        plateau_n=int(x["plateau"].sum()),
        hits=int(x["hit"].sum()),
        stats=stats,
        history_age_ms={
            k: [float(m(z / rb.MS)) for m in [np.min, np.median, np.max]]
            for k in ["state", "imu", "cmd", "previous_mit"]
            for z in [x["history_target_ns"] - x["history_" + k + "_ns"]]
        },
        model_interface="P30W conditional replay, offline proxy labels, not PPO rollout",
        numpy=np.__version__,
        ort=rb.ort.__version__,
    )
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
