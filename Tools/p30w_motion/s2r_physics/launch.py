"""Fixed source trajectories and candidate grid, train pair first."""
from concurrent.futures import ProcessPoolExecutor
import p30_pair as p
from p30_pair import np,dyn,json,OUT,MS
from time import monotonic
from pathlib import Path
import sys, os
from unittest.mock import patch

def key(profile):
    return 'factory' if profile=='factory' else 'ref_mu%.2f_drag%.2f_lag%d'%tuple(profile)

class CommonClock:
    def __init__(self,t0,t1,tc,u):
        self.args=(t0,t1,dyn.STEP_NS)
        changed=tc[1:][np.any(u[1:,3::4]!=u[:-1,3::4],axis=(1,2))]
        all_edges=(changed[:,None]+MS*np.arange(6)).ravel()
        self.extra=all_edges[(all_edges>t0)&(all_edges<t1)]
        self.called=0
    def __getattr__(self,k):
        return getattr(np,k)
    def arange(self,*args,**kwargs):
        x=np.arange(*args,**kwargs)
        if args==self.args:
            self.called+=1
            return np.union1d(x,self.extra)
        return x

def replay(i,profile,folder,right_only=False):
    w=p.cut(p.load(),i,right_only=right_only)
    card,stock,ref=p.model_set()
    robot,params=p.configure((card,stock,ref),profile)
    # Include every tested wheel latency edge in every ref_j candidate.
    t0,t1,init,tc,u=[w[k] for k in ('t0','t1','initial','tc','u')]
    grid=CommonClock(t0,t1,tc,u)
    if profile!='factory':
        with patch.object(dyn,'np',grid):
            sim=p.simulate(robot,params,t0,t1,init,tc,u)
        p.require(grid.called==1,'grid unused')
    else:
        sim=p.simulate(robot,params,t0,t1,init,tc,u)
    when=sim['t_ns']
    p.require(when[0]==t0 and when[-1]==t1 and np.max(np.diff(when))<=dyn.STEP_NS,'solver times')
    delay,drag=dyn.parameter_arrays(params)
    actual=tc.searchsorted(when[:,None]-delay,'right')-1
    compare=sim.get('effective_command_index',np.repeat(sim['command_index'][:,None],16,axis=1))
    p.require(np.array_equal(actual,compare) and actual.min()>=0,'history')
    selected=u[actual,np.arange(16)]
    pos,vel,ff,kp,kd,cap=selected.transpose(2,0,1)
    lim=np.minimum(cap,robot.limits)
    np.testing.assert_allclose(np.clip(ff+kp*(pos-sim['q'])+kd*(vel-sim['dq']),-lim,lim),sim['tau'],rtol=0,atol=1e-10)
    path=folder/key(profile)
    path.mkdir()
    q=sim['quat_xyzw']
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,0]**2+q[:,1]**2),-1,1)))
    print(i,key(profile),len(when),'max tilt',round(tilt.max(),3),'yaw range',np.ptp(p.yaw(q)),'xyz-end',sim['base_xyz'][-1],flush=True)
    # Keep all native trajectory samples and the consumed active channels.
    np.savez(path/'trajectory.npz',**{k:sim[k] for k in ('t_ns','q','dq','tau','acc','gyro','quat_xyzw','base_xyz','command_change')})
    data=dict(group=i,right_only=right_only,parameters=profile,anchor_ns=w['gates'].tolist(),t0=t0,t1=t1,initial={k:x.tolist() for k,x in init.items()},
              input=w['audit'],limits=robot.limits.tolist(),step_ns=dyn.STEP_NS,
              damping=robot.model.dof_damping.tolist(),frictionloss=robot.model.dof_frictionloss.tolist(),
              delay_ns=delay.tolist(),max_tilt_deg=float(tilt.max()),clock_hash=p.sha(when),
              base_model_sha256=dyn.model_fingerprint(ref if profile!='factory' else stock),xml=robot.sources,
              verified_torque=True,simulated=when.size)
    (path/'run.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    return data

def job(spec):
    return replay(*spec)

def prepare(run,ix,candidates):
    folder=run/('fit' if ix==0 else 'holdout')
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(job,[(ix,prof,folder) for prof in candidates]))

if __name__=='__main__':
    run=OUT/'v1'
    run.mkdir()
    prepare(run,0,['factory',(.7,1,0)])
    prepare(run,0,[(mu,d,0) for mu in (.5,.7) for d in (0,.5,1,2) if (mu,d)!=(.7,1)])
