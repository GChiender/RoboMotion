"""Separate physical continuation after the dispatcher simulation ended in REVIEW."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,sys,json
import numpy as np
from .panel_loop import sim


def stats(q):
    travel=np.linalg.norm(q[:,:2]-q[0,:2],axis=1)
    v=np.hypot(q[:,7],q[:,8])
    omega=np.abs(q[:,12])
    w,x,y,z=q[:,3:7].T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1.-2*(z*z+y*y)))
    return dict(duration_ms=(len(q)-1)*20,max_drift_mm=float(1000*travel.max()),
          heading_deg=float(np.degrees(abs(yaw-yaw[0]).max())),peak_mm_s=float(v.max()*1000.),
          spin=float(omega.max()),still=bool(v.max()<=.01 and omega.max()<=.05))


def one(args):
    root,r,mode=args
    folder=root/r['group']/r['name'];src=folder/'trace.npz'
    sim.require(sim.sha(src)==r['npz'],'input hash')
    meta=json.loads((folder/'review.json').read_text())
    room=next(s for s in sim.layouts() if s['id']==meta['layout'])
    w,probe=sim.setup(room,'flat',meta['model'])
    zero=np.zeros(3)
    def advance(cmd):
        _,hit=probe.step(w,cmd)
        sim.require(not hit and not getattr(probe,'issue',None),'contact')
        return np.r_[w.data.qpos[:7],w.data.qvel[:6]]
    with np.load(src,allow_pickle=False) as a:
        warm=np.array([advance(zero) for _ in range(160)])
        np.testing.assert_array_equal(warm,a['warm'])
        prefix=np.array([advance(u) for u in a['command']])
        np.testing.assert_array_equal(prefix,a['plant'][:,:13])
    i=meta['checks'][-1]['ms']//20
    tail=np.array([advance(zero) for _ in range(1500)])
    q=np.vstack((prefix[i-1:],tail))
    detail=stats(q)
    delta=float(np.linalg.norm(q[-1,:2]-meta['tasks'][len(meta['replies'])][1])*1000.)
    dest=root/'延续'/(r['group']+'_'+r['name']+'.npz')
    if mode=='run':
        with dest.open('xb') as f:np.savez_compressed(f,pose_rates=q)
    else:
        with np.load(dest,allow_pickle=False) as z:np.testing.assert_array_equal(q,z['pose_rates'])
    return dict(group=r['group'],name=r['name'],prefix_steps=len(prefix),**detail,last_goal_mm=delta,
                sha=sim.sha(dest))


def run(out,mode):
    if mode=='run':(out/'延续').mkdir()
    sources=json.loads((out/'results.json').read_text())
    jobs=[(out,r,mode) for r in sources if r['why']]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(one,jobs))
    p=out/'延续/追加停稳.csv'
    if mode=='run':
        with p.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        with p.open(encoding='utf-8-sig',newline='') as f:
            sim.require(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows],'changed')
    print(mode,len(rows),sum(r['still'] for r in rows),max(rows,key=lambda r:r['max_drift_mm']))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
