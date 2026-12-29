"""Same MIT, compare a no-slip planar initial velocity against zero. Pure simulation."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys
import numpy as np
import mujoco as mj
from brake_native import (
    jobs,
    filename,
    past_indices,
    rep,
    tl,
    MS,
    N,
    STEP,
    checked_data,
    delays,
    stats,
    BASE,
    ROOT,
)
from contact_readout import predicted
from review import check, close, load_trace

ORIGINAL = BASE / "mit_native"


def rotate(g, omega, dt):
    check(abs(dt) <= 0.01 and np.isfinite([g, omega]).all(), "invalid observation time")
    w = np.cross(g, omega)
    t = np.linalg.norm(omega) * dt
    return (
        g
        + dt * np.sinc(t / np.pi) * w
        + 0.5 * dt * dt * np.sinc(t / (2 * np.pi)) ** 2 * np.cross(w, omega)
    )


def world_velocity(quat, body):
    check(
        quat.shape == (4,)
        and np.isfinite(quat).all()
        and abs(np.linalg.norm(quat) - 1) < 1e-8
        and body.shape == (2,)
        and np.isfinite(body).all(),
        "invalid rotation",
    )
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, quat)
    basis = mat.reshape(3, 3)[:2, :2].T
    check(mat[8] > 0.65, "near singular")
    vel = np.linalg.solve(basis, body)
    close(basis @ vel, body, "wrong velocity frame")
    return vel


def estimate(source, begin):
    samples = {}
    ages = {}
    for name in ("state", "imu"):
        t = source[name + "_board_ns"]
        j = t.searchsorted(begin, side="right") - 1
        check(j >= 0 and 0 <= begin - t[j] <= tl.real.MAX_MS[name] * MS, "stale")
        samples[name] = source[name][[j]]
        ages[name + "_age_ms"] = float(begin - t[j]) / MS
    init = tl.real.observed_initial(samples)
    quat = init["quat"] / np.linalg.norm(init["quat"])
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, quat)
    age = (ages["imu_age_ms"] - ages["state_age_ms"]) * 0.001
    g = rotate(-mat[6:], init["omega"], age)
    mask, body = predicted(init["omega"], g, init["q"], init["dq"])
    world = world_velocity(quat, body)
    return (
        init,
        world,
        dict(
            **ages,
            lowest="+".join(np.array(["FL", "FR", "RL", "RR"])[mask]),
            body_vx=body[0],
            body_vy=body[1],
            vx=world[0],
            vy=world[1],
        ),
    )


def run(raw, c, job):
    _, mu, queue, lag, origin = job
    focus = c.t if origin == "grid" else c.edge
    begin = focus - lag * MS
    init, v, meta = estimate(raw, begin)
    w = rep.cd.physical(
        rep.World(controller=rep.Controller(), delays_ms=delays(queue)), mu, 100
    )
    w.reset(**init)
    check(not w.data.qvel[:3].any(), "initial base velocity")
    w.data.qvel[:2] = v
    n = lag * MS // STEP
    ix = past_indices(raw["target_board_ns"], begin, n + N, delays(queue))
    u = raw["target"][ix, np.arange(16), :6]
    rep.checksteps(w, u)
    ref = load_trace(ORIGINAL / filename(job))
    check(ref["u"].tobytes() == u[n:].tobytes(), "changed MIT")
    pre = np.zeros(16, dtype=int)
    for cmd in u[:n]:
        pre += rep.advance(w, cmd)[0]
    initial = np.r_[w.data.qpos, w.data.qvel]
    if n == 0:
        old = ref["init"].copy()
        old[w.model.nq : w.model.nq + 2] = v
        np.testing.assert_array_equal(old, initial)
    d, _, _ = rep.rollout(w, u[n:], mu)
    d.update(init=initial, u=u[n:], pre_saturated=pre)
    meta.update(
        applied_sha=sha256(u.tobytes()).hexdigest(),
        sample_sha=sha256(ix.tobytes()).hexdigest(),
        origin_ns=int(focus),
        initial_ns=int(begin),
        board_offset_ms=float(c.t - c.edge) / MS,
    )
    return d, meta


def mark(k):
    return (k[0], k[1], "rolling_" + k[2], k[3], k[4])


def init(data, folder):
    global shared, dest
    shared = data
    dest = folder


def one(k):
    raw, events = shared
    c = events[k[0]]
    d, meta = run(raw, c, k)
    records = stats(mark(k), c, raw, d, meta)
    with (dest / filename(k)).open("xb") as f:
        np.savez_compressed(f, **d)
    return records


if __name__ == "__main__":
    folder = ROOT / sys.argv[1]
    data = checked_data()
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(
        int(sys.argv[2]), initializer=init, initargs=(data, folder)
    ) as pool:
        table = list(pool.map(one, jobs()))
    for i, name in enumerate(["manifest", "windows", "axes"]):
        items = [t[0] for t in table] if i == 0 else [q for t in table for q in t[i]]
        tl.table(folder / (name + ".csv"), items)
        print(name, len(items), flush=True)
