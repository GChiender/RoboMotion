"""Post-freeze audit only. Reconstruct MIT demand; no torque or power telemetry."""
import sys
from pathlib import Path

import numpy as np

from s2r_stride.stride import HERE,phase,base,free,DEV,CHECK,MS,require,sha,table,load,write
from .rate import SPEED,TORQUE,GRID


def proxy(v,jt,u,mt,back):
    k=mt.searchsorted(jt,'right')-1-back
    if (back not in (0,1) or min(k)<0 or np.any(np.diff(mt)<=0)
            or np.any(np.diff(jt)<=0) or not np.isfinite(v).all()
            or not np.isfinite(u[k]).all() or np.any(u[k,:,3]!=0)
            or np.any(u[k,:,5]<=0)):
        raise ValueError('causal wheel feedback and velocity-only MIT required')
    cap=np.minimum(TORQUE,u[k,:,5])
    tau=u[k,:,2]+u[k,:,4]*(u[k,:,1]-v)
    return np.clip(tau,-cap,cap),jt-mt[k]


def audit(out):
    phase.WORK=base.policy_clock.WORK=HERE
    result=load(out/'回执.json')
    require(sha(out/'冻结.json')==result['frozen'],'freeze')
    chosen=result['selected']
    mode,cap=GRID[chosen]
    rows=[]
    for split in (DEV,CHECK):
        for key,raw,a,_ in free.source(split):
            order=[list(raw['joint_names']).index(n) for n in a['names'][-4:]]
            bounds=a['t'][[0,-1]]
            l,r=raw['send_ns'].searchsorted(bounds,'right')
            t=raw['send_ns'][l:r]
            v=raw['dq'][l:r][:,order]
            raw_mit=raw['raw_target'][:,order,:6]
            for back in (0,1):
                demand,age=proxy(v,t,raw_mit,raw['raw_target_send_ns'],back)
                require(age.max()<=(4+4*back)*MS,'MIT age')
                power=np.maximum(0.,demand*v)
                top=power.max(1) if mode=='wheel' else power.sum(1)
                env=(power>0)&(abs(demand)>TORQUE*np.maximum(0.,1.-abs(v)/SPEED))
                rows.append(dict(series=key,mit_back=back,n=len(v),first_ns=t[0],last_ns=t[-1],
                      max_gap_ms=max(np.diff(t))/MS,max_age_ms=max(age)/MS,speed_max=abs(v).max(),
                      request_max=abs(demand).max(),peak_W=power.max(),bank_W=power.sum(1).max(),
                      envelope_steps=env.any(axis=1).sum(),trial=chosen,mode=mode,cap_W=cap,
                      above_n=(top>cap).sum(),above_fraction=(top>cap).mean(),p99_W=np.quantile(top,.99)))
    table(out,'真机指令估计',rows)
    write(out/'核对.json',dict(receipt=sha(out/'回执.json'),code=sha(Path(__file__)),
          table=sha(out/'真机指令估计.csv'),measured_power=False))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
