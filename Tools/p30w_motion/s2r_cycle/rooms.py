"""Replay frozen patrol v5 with simulated sensor age. Local workers only."""
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from patrol30 import body, coupled
from patrol30.scenes import scenes
from patrol30.extra import extra
from patrol30.batch import sha,dump


def integrate(w, cmd):
    """Only policy observations age. Collision, tilt and route guard signals remain current."""
    d, m = w.data, w.model
    if w.period != 40 or m.opt.timestep != .0005 or list(w.delay) != [8]*4+[0]*12:
        raise ValueError('unexpected simulation clock')
    if w.previous is None:
        w.aged = (d.qvel[3:6].copy(), w.gravity(), d.qpos[w.qi], d.qvel[w.vi])
    mit = w.actor.step(*w.aged, cmd)
    if w.previous is None:
        w.previous = mit.copy()
        w.previous[:,0] = w.actor.q0
        w.previous[:,1] = 0.
    first = np.where(w.delay[:,None]>0, w.previous, mit)
    for active,a,b in [(first,0,8),(mit,8,40)]:
        q,dq,ff,kp,kd,cap = active.T
        cap = np.minimum(cap,w.limit)
        for i in range(a,b):
            tau = ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
            d.ctrl[w.ai] = np.clip(tau,-cap,cap)
            mj.mj_step(m,d)
            if d.ncon:
                ids = d.contact.geom
                if ((ids>0)&(ids<m.body_geomnum[0])).any():
                    return mit,body.wall(d,m)
            if i==29:
                gyro, gravity = d.qvel[3:6].copy(), w.gravity()
            if i==35:
                pos, vel = d.qpos[w.qi],d.qvel[w.vi]
    w.previous = mit
    w.aged = (gyro,gravity,pos,vel)
    w.steps += 1
    if any(x.number for x in d.warning) or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
        raise RuntimeError('integration fault')
    return mit,None


@contextmanager
def using_ages():
    # The frozen module has no integrator argument. Only a private worker can change its binding.
    if coupled.step is not body.step:
        raise RuntimeError('nested physics substitution')
    try:
        coupled.step = integrate
        yield
    finally:
        coupled.step = body.step


def run_one(args):
    with using_ages():
        return coupled.trial(args)


def run(base,out,ids):
    frozen = base/'验收证据/frozen.sha256'
    for entry in frozen.read_text().splitlines():
        expected, name = entry.split(maxsplit=1)
        if sha(Path(name))!=expected:
            raise ValueError('unfrozen patrol')
    layouts = [s for s in scenes()+extra() if not ids or s['id'] in ids]
    if len(layouts)!=(len(ids) if ids else 36):
        raise ValueError('invalid layout count')
    out.mkdir(parents=True)
    dump(out/'controller.json',dict(frozen_sha256=sha(frozen),adapter_sha256=sha(Path(__file__)),
             joint_age_ms=2,imu_age_ms=5,actuator_hip_delay_ms=4,period_ms=20,guard_ms=200,
             variant='v5 unchanged with aged ONNX inputs, true simulated pose for route'))
    with ProcessPoolExecutor(max_workers=min(14,len(layouts))) as pool:
        rows = list(pool.map(run_one, [(s,out,True,'approach') for s in layouts]))
    dump(out/'results.json',rows)
    print('passed',sum(r['passed'] for r in rows),len(rows))


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
