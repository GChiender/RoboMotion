"""Synthetic recovery test against wheel loads solved in a free SR9 rollout."""
import mujoco as mj
import numpy as np
from s2r_isolation.state_run import replay
from s2r_coast.load_contact import normals
from .motion import check
from .motion_observer import LEGS,solve

def virtual(tag,w,ids,origin,tape,step):
    # Keep joint and gyro subsampling interleaved. The initial state has v=0.
    table={int(g):i for i,g in enumerate(ids)}
    sol=np.zeros((161,4))
    vel=np.zeros((162,3))
    vel[0]=origin.qvel[:3]
    def watch(i,d):
        sol[i]=normals(w.model,d,table)
        vel[i+1]=d.qvel[:3]
        check(abs(sol[i].sum()-d.qfrc_constraint[2])<1.e-8,'wheel force')
    trace,torque=replay(w,origin,tape[:161],watch)
    rows=[]
    for n in range(4):
        # These 0.5 ms states are not fed into the inverse model directly.
        lo=40*n
        hi=lo+40
        idx=np.arange(lo,hi+1,10)
        t=tag['seed']+step*idx
        j=idx-idx%4
        joint=np.stack((trace[j,10:26],trace[j,26:42],torque[j]),axis=-1)
        z=np.c_[np.zeros((5,3)),trace[idx,7:10],trace[idx][:,[4,5,6,3]]]
        measured=np.diff(vel[idx],axis=0)/(step*10.e-9)
        acc=np.vstack((measured[0],(measured[:-1]+measured[1:])*.5,measured[-1]))
        for k,i in enumerate(idx):
            mat=np.empty(9)
            mj.mju_quat2Mat(mat,trace[i,3:7])
            z[k,:3]=mat.reshape(3,3).T@(acc[k]-w.model.opt.gravity)
        x=solve(w,ids,t,z,torque[j],tag['seed']+step*j,joint)
        normal=sol[lo:hi].mean(0)
        check(abs((x['acceleration'][1:]+x['acceleration'][:-1]).sum()*step*5.e-9-
                  (vel[hi,2]-vel[lo,2]))<1.e-8,'synthetic duration')
        mass=w.model.body_subtreemass[1]
        ref=vel[hi,2]
        for arm in ('dynamic','static','equal','lowest','base'):
            known=arm in x['loads']
            pred=x['loads'][arm]['normal'] if known else np.full(4,mass*9.81/4) if arm=='equal' else None
            score=x['vz'][arm]
            def diagonal(v):
                return float(v[0]+v[3]-v[1]-v[2])
            row=dict(**tag,window=n,end=t[-1],arm=arm,vz=score,true_vz=ref,velocity_error=score-ref,
              true_diag=diagonal(normal),pred_diag=diagonal(pred) if pred is not None else None,
              load_mae=abs(normal-pred).mean() if pred is not None else None,
              load_total=normal.sum(),pred_total=pred.sum() if pred is not None else None)
            row.update({'truth_'+leg:v for leg,v in zip(LEGS,normal)})
            row.update({'est_'+leg:pred[k] if pred is not None else None for k,leg in enumerate(LEGS)})
            rows.append(row)
    return rows,trace,torque,sol
