from pathlib import Path
from copy import deepcopy
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from core_v03.controller import DT, _smooth, MID, YAW_CAP
from joined import Joined
from check_grid import warm
from fixed_cases import schedule, ZERO, tl, metrics
from trials import cases
from torque.substeps import trace


class Probe(Joined):
    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.active and not self.rested and self.age > 1:
            mode, scale, ids, window = self.label.split("_")
            tau = u[2, 4] / u[2, 3]
            t = self.phase
            if window == "late":
                gate = _smooth((t - .275) / .145) * (1 - _smooth((t - .42) / .08))
            if window == "swing":
                gate = _smooth((t - .05) / .225) * (1 - _smooth((t - .42) / .08))
            gate *= _smooth((abs(self.velocity[2]) - MID)/(YAW_CAP - MID))
            damp = dict(imp=tau, tick=DT, half=DT/2, pole=tau*DT/(tau+DT))[scale]
            for i, sign in [(2,1.0)] if ids == "rl" else [(2,1.0),(1,-1.0)]:
                if mode == "hip":
                    u[i,0] -= sign * gate * damp * max(0.,sign*dq[i])
                if mode == "knee":
                    u[i+8,0] -= gate * damp * max(0.,dq[i+8])
                if mode == "ref":
                    u[i,0] -= sign * gate * damp/tau * max(0., sign * (u[i,0]-q[i]))
        return u


def worker(job):
    label, (sh,mu,r,n,g,s,m) = job
    w = deepcopy(WORLDS[sh,mu,r,n,g])
    w.controller.__class__ = CLASS
    w.controller.label = label
    _, b, c = schedule(sh, r, n, g, s, m)
    rec = dict(label=label,shape=sh,mu=mu,pause=g)
    try:
        status, d, raw = trace(w,b,len(b),c)
    except ValueError as e:
        if 'unexpected contact' not in str(e):raise
        return dict(**rec,good=0,clips=w.saturation.sum(),touch=-1)
    f = raw["normal"]
    yaw = np.unwrap(d["yaw"])
    angle = np.degrees(np.median(yaw[-25:]) - yaw[0])
    meas=metrics(d,0,len(b))
    return dict(**rec,good=int(status=="complete" and np.linalg.norm(d["last_vel"][:3])<.03 and np.linalg.norm(d["last_vel"][3:6])<.06),clips=w.saturation.sum(),touch=meas["touch"],pre=meas['pre'],early=f[:960,2].max(),full=f[:,2].max(),smooth=np.convolve(f[:,2],np.ones(40)/40,mode='valid').max(),ns=f[:,2].sum()*.0005,four=f.max(),error=angle-np.degrees(DT*sum(b)),xy=meas['peak_xy_m'],drift=meas['drift_m'],wz=max(abs(d['gyro'][:,2])))

def run(cls, labels, inputs=cases("failure")):
    global WORLDS, CLASS
    WORLDS={}
    CLASS=cls
    for sh,mu,r,n in sorted(set(k[:4] for k in inputs)):
        w=warm(mu,schedule(sh,r,n,0,1,n)[0],Joined)
        done=0
        for g in sorted(set(k[4] for k in inputs if k[:4]==(sh,mu,r,n))):
            while done<g:
                w.step(ZERO)
                done+=1
            WORLDS[sh,mu,r,n,g]=deepcopy(w)
    with ProcessPoolExecutor(max_workers=4) as p:
        rr = list(p.map(worker,product(labels,inputs)))
    rr.sort(key=lambda r:-len(r))
    tl.table(Path(sys.argv[1]),rr)
    for label in labels:
        for sh in ["step","smooth"]:
            rs=[r for r in rr if r["label"]==label and r["shape"]==sh]
            ok=[r for r in rs if r["good"]]
            print(label,sh,len(ok),sum(r['clips'] for r in rs),sum(r['touch'] for r in rs),sum(r['pre'] for r in ok),*['%.3f'%max(abs(r[k]) for r in ok) for k in ["early","full","smooth","four","error","xy","drift","wz"] if ok],flush=True)

if __name__=="__main__":
    run(Probe, ["_".join(p) for p in product(['hip'],['tick','imp'],['rl','diag'],['late'])]+['knee_tick_rl_late','ref_tick_diag_late'])
