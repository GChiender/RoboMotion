"""Compare the same exact 17 reference histories with previous Joined captures."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from arc_contact import Contact
from check_grid import warm
from focus import ROOT as PREVIOUS, loads
from fixed_cases import tl, rows, schedule, metrics
from torque.substeps import trace


def paired(job):
    out, r = job
    sh = r["shape"]
    g = int(r["pause"])
    n = 150 if sh == "step" else 250
    before, after, stand = schedule(sh, -1.3, n, g, 1, n)
    w = warm(0.9, before, Contact)
    v = []
    w.contact_callback = lambda model, d: v.append(d.qvel[:6].copy())
    status, d, raw = trace(w, after, len(after), stand)
    assert status == "complete"
    v = np.stack(v)
    f = raw['normal']
    with np.load(PREVIOUS / 'verified/focus' / r['record']) as ref:
        for key, value in [("before",before),("after",after),("accepted",d['accepted']),("cmd",d["cmd"]),("normal",f[:960]),("phys",v[:960]),("mit",d['mit'][:24])]:
            np.testing.assert_array_equal(value, ref[key][:len(value)])
    theta = np.unwrap(d['yaw'])
    speed, omega = [np.linalg.norm(a, axis=1).max() for a in np.split(v[-1000:],2,axis=1)]
    new = dict(
        **loads(f), **metrics(d,0,len(after)), quiet500=int(speed<.03 and omega<.06),
        error=np.degrees(np.median(theta[-25:])-theta[0])-float(r['target']),
        phys_peak=abs(v[:,5]).max(), early_rl_n=f[:960,2].max(),
    )
    case=f"{sh}_{g:02d}"
    np.savez_compressed(out/(case+'.npz'), **d, phys=v, before=before, after=after, normal=f)
    pair=dict(shape=sh,pause=g,record=case+".npz")
    for field in ['early_rl_n','rl_n','rl_ms','rl_20n','rl_ns','all_n','error','peak_xy_m','drift_m','phys_peak','quiet500','clips','touch','pre']:
        pair["joined_"+field]=float(r[field])
        pair["candidate_"+field]=new[field]
    return pair


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    jobs=[(out,r) for r in rows(PREVIOUS/'verified/focus/paired.csv') if r['group'] in ('direct','shaped') and r['branch']=='integrated']
    assert len(jobs)==17
    with ProcessPoolExecutor(max_workers=4) as p:
        rr=list(p.map(paired,jobs))
    tl.table(out/'paired.csv',rr)
    for sh in ('step','smooth','all'):
        cases=[r for r in rr if sh=='all' or r['shape']==sh]
        print(sh, len(cases))
        for k in ['early_rl_n','rl_n','rl_20n','rl_ns','all_n','error','peak_xy_m','drift_m','phys_peak','quiet500','clips','touch','pre']:
            old, new = [np.array([abs(r[v+"_"+k]) for r in cases]) for v in ("joined","candidate")]
            print('%12s %3d improved %3d equal    max %.5f → %.5f mean %.5f → %.5f'%(k,(new<old).sum(),(new==old).sum(),old.max(),new.max(),old.mean(),new.mean()))
