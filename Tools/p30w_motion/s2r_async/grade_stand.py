"""Zero request, isolated physics only. No graph, hardware client or policy file is modified."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import sys
from . import ground as g,ground_stress
from s2r_dispatch.collate import csv_out,load,sha,require
from s2r_dispatch import mission


def stand(m,q,mode):
    if mode not in ('base','elastic','damp') or np.shape(q)!=(4,) or not np.isfinite(q).all() or \
       m.shape!=(16,6) or not np.all(m[-4:]==[0.,0.,0.,0.,5.,60.]):raise ValueError('factory stand only')
    out=m.copy()
    if mode=='elastic':
        out[-4:,0]=q
        out[-4:,3]=8.
    elif mode=='damp':out[-4:,4]=12.
    return out


def run(job):
    archive,out,surface,model,mode=job
    with ExitStack() as stack:
        if surface=='SDW':stack.enter_context(ground_stress.experiment())
        stack.enter_context(patch.dict(g.sim.gc.EXTRA,g.SURF))
        stack.enter_context(patch.object(g.hold_plant,'mu',g.mu))
        stack.enter_context(patch.object(g.grade,'mu',g.mu))
        stack.enter_context(patch.object(g.hold_plant,'Hold',mission.ramp.Ramp))
        scene=g.rooms()['P81']
        w,p=g.sim.setup(scene,surface,model)
        g.physical(w,p,surface,model)
        cmd=np.zeros(3)
        for _ in range(160):
            _,hit=p.step(w,cmd)
            require(not hit,'warm up')
        anchor=w.aged[2][-4:].copy()
        actor=w.actor.step
        w.actor.step=lambda *a:stand(actor(*a),anchor,mode)
        q,v=w.data.qpos,w.data.qvel
        origin=q[:7].copy()
        values=np.empty((60000,9))
        count=0
        step=g.mj.mj_step
        def log(m,d):
            nonlocal count
            step(m,d)
            values[count]=[q[0],q[1],q[2],np.hypot(*v[:2]),np.linalg.norm(v[3:6]),
                np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)),np.mean(v[w.vi[-4:]]),
                np.max(abs(d.ctrl[w.ai[-4:]])),np.mean(q[w.qi[-4:]]-anchor)]
            count+=1
        stack.enter_context(patch.object(g.mj,'mj_step',log))
        plant=[];mits=[]
        for _ in range(1500):
            mit,hit=p.step(w,cmd)
            require(not hit and q[2]>.25 and values[count-1,5]<.78,'solver')
            plant.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            mits.append(mit)
        require(count==60000 and np.isfinite(values).all(),'timing')
        if surface in ('DW','SDW') and mode=='base' and model=='sr9':
            path=archive/surface/'xyz/P81_sr9_hybrid_normal/P81_sr9_flat_clean/trace.npz'
            with np.load(path) as original:
                np.testing.assert_array_equal(plant[:400],original['plant'])
                np.testing.assert_array_equal(mits[:400],original['mit'])
        delta=np.linalg.norm(values[:,:2]-origin[:2],axis=1)*1000
        quiet=(values[:,3]<=.01)&(values[:,4]<=.05)
        file=out/f'{surface}_{model}_{mode}.npz'
        with file.open('xb') as f:
            np.savez_compressed(f,fields=['x','y','z','speed_xy','gyro_norm','tilt','mean_omega','max_effort','mean_wheel_delta'],
                 motion=values,position=origin,reference=anchor,plant=plant,mit=mits,command=cmd)
        return dict(surface=surface,model=model,mode=mode,d8=delta[15999],d30=delta[-1],
             peak_mm=max(delta),last10_mm=np.linalg.norm(values[-1,:2]-values[-20001,:2])*1000,
             rolling_mm=108*values[-1,8],last_speed_mm_s=max(values[-5001:,3])*1000,
             final_continuous=int(quiet[-5001:].all()),over60=int(sum(r[2] for r in p.effort[160:])),
             peak_nm=max(values[:,7]),max_tilt_deg=np.degrees(max(values[:,5])),sha=sha(file))


def main(archive,out):
    g.d.offline()
    out.mkdir()
    jobs=[(archive,out,s,m,a) for s in ('F','U','D','DW','SDW') for m in ('sr9','fit1')
          for a in ('base','damp','elastic')]
    with g.ProcessPoolExecutor(10) as pool:rows=list(pool.map(run,jobs))
    for r in rows:
        first=out/f"{r['surface']}_{r['model']}_base.npz"
        other=out/f"{r['surface']}_{r['model']}_{r['mode']}.npz"
        with np.load(first) as a,np.load(other) as b:
            for k in ('reference','position','command'):np.testing.assert_array_equal(a[k],b[k])
        print(r['surface'],r['model'],r['mode'],round(r['peak_mm'],3),r['final_continuous'],r['over60'])
    csv_out(out/'静立.csv',rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
