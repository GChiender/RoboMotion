"""Does the sit candidate also transfer to raw SE2-driven locomotion?"""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from . import rotate
from .rotate import timed
from .support import require,sha,MS,write


def slow(target,v):
    require(target.shape==v.shape and v.ndim==2 and v.shape[1]==4 and np.isfinite(target+v).all(),'layout')
    active=abs(target)>=1.
    n=active.sum(0)
    low=(active & (abs(v)<.05)).sum(0)
    return dict(targets=n.tolist(),low=low.tolist(),
                fraction=[float(b/a) if a else None for a,b in zip(n,low)])


class Observed(rotate.Transfer):
    def __init__(self,raw,grid,p):
        self.tracing=False
        super().__init__(raw,grid,p)
        self.tracing=True
        names=list(self.actor.driver.walk.names)
        self.legs=[names.index(n) for n in rotate.st.dyn.JOINTS[3::4]]
        self.ids=self.vi[self.legs]
        self.logs=np.zeros((len(grid)*40,4,4))
        self.k=0

    def _advance(self,mit,length):
        if not self.tracing:return super()._advance(mit,length)
        for _ in range(length):
            m,d=self.world.model,self.world.data
            rec=self.logs[self.k]
            rec[:,0],rec[:,1]=mit[self.legs,1],d.qvel[self.ids]
            super()._advance(mit,1)
            rec[:,2]=d.qfrc_actuator[self.ids]
            mask=d.efc_type==mj.mjtConstraint.mjCNSTR_FRICTION_DOF
            force=np.zeros(m.nv)
            force[d.efc_id[mask]]=d.efc_force[mask]
            rec[:,3]=force[self.ids]
            self.k+=1


def one(args):
    raw,src,out,group,loss=args
    signal=timed.load_raw(raw)
    g=timed.group(signal,group)
    actor=Observed(signal,g['board'],(True,3,loss,1.,0))
    score,arr=timed.compare(actor,g,signal)
    require(actor.k==len(actor.logs),'count')
    if loss!=3.:
        i=8 if loss==0 else 12
        with np.load(src/f'g{group+1}_m{i:02d}.npz') as prior:
            for k,v in arr.items():np.testing.assert_array_equal(prior[k],v)
    time=g['board'][0]+np.arange(actor.k,dtype=np.int64)*500000
    require(np.array_equal(time[::40],arr['board']),'clock')
    u,v,tau,res=np.moveaxis(actor.logs,-1,0)
    require(np.max(abs(res))<=loss+1e-6,'friction limit')
    require(loss==0 or np.max(abs(res))>0,'no friction')
    stats=[]
    for a,b in g['edges']:
        idx=(time>=a+1000*MS)&(time<b-1000*MS)
        stats.append(dict(slow(u[idx],v[idx]),mean_motor_nm=np.mean(abs(tau[idx]),0).tolist(),
                          mean_friction_nm=np.mean(abs(res[idx]),0).tolist(),
                          near_limit=np.mean(abs(res[idx])>.99*loss,0).tolist() if loss else None))
    path=out/f'g{group+1}_loss{loss}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**arr,time=time,velocity_target=u,wheel_dq=v,
           wheel_tau=tau,wheel_resistance=res,wheel_names=rotate.st.dyn.JOINTS[3::4])
    return dict(score,group=group+1,loss=loss,motor=stats,sha256=sha(path),file=path.name)


def run(raw,src,out):
    upstream=src/'前髋分离/frozen.json'
    require(json.loads(upstream.read_text())['best']==[0.,0.,3.],'support')
    out.mkdir()
    write(out/'plan.json',dict(script=sha(Path(__file__)),upstream=sha(upstream),raw=sha(raw),
          clock_step_ms=.5,thresholds=[1.,.05],loss=[0.,1.5,3.]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(one,[(raw,src/'原厂转向',out,g,w) for g in [0,1] for w in (0.,1.5,3.)]))
    write(out/'scores.json',rows)
    for r in rows:
        print(r['group'],r['loss'],*[round(r[k],4) for k in ['yaw_rmse_deg','worst_leg_rmse','worst_wheel_rmse']],
             r['pass_count'],np.round([np.mean(v['fraction']) for v in r['motor']],4))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
