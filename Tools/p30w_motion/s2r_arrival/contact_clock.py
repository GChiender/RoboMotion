"""Stress the scoring clock without leaking future data into any simulation."""
import sys
from pathlib import Path
import numpy as np
from . import contact_run as c
s,r,g=c.s,c.r,c.g

def run(o,source,out):
    if r.sha(source)!=r.gravity_run.SOURCE:raise ValueError('source')
    with np.load(source)as raw:
        imu=raw['imu'];it=raw['imu_board_ns']
        state=raw['state'];jt=raw['state_board_ns']
        names=list(raw['joint_names'])
    rows=[]
    w=s.world().world
    for e in range(1,5):
        with np.load(o/r.GRAVITY/f'E{e}.npz')as z:
            order=[names.index(name) for name in z['axis']]
            par=z['par']
            S,B=g.rotate(par[4:]),g.rotate(par[:2])
            at=z['t'][0]
            pos=it.searchsorted(at)-1
            if it[pos]!=z['imu_ns'][1]:raise ValueError('origin')
            for shift in (-1,0,1):
                ix=slice(pos+shift,pos+shift+13)
                tt=it[ix]
                diff=np.diff(tt)
                if len(tt)!=13 or diff.min()<=0 or diff.max()>10_000_000:raise ValueError('imu gap')
                for step in (-2.,-.5,0.,.5,2.):
                    q=tt+int(step*1e6)
                    jj=slice(jt.searchsorted(q[0])-1,jt.searchsorted(q[-1])+1)
                    zt=jt[jj];x=state[jj][:,order]
                    if min(np.diff(zt))<=0 or max(np.diff(zt))>4_000_000:raise ValueError('feedback gap')
                    if not np.all(x[:,:,5]==4096) or x[:,:,6].any():raise ValueError('fault')
                    H=r.gravity_run.observed(w.model,w,S,B,q,imu[ix],zt,x[:,:,:2])
                    if shift==step==0:np.testing.assert_array_equal(H,z['measured_H'][:len(tt)])
                    for n in (4,12):
                        rows.append(dict(event=e,ms=5*n,shift_imu_frames=shift,query_joint_ms=step,start_ns=int(tt[0]-at),
                             duration_ns=int(tt[n]-tt[0]),reference=(H[n]-H[0]).sum()))
    s.csv_out(out/'时钟.csv',rows)
    print(len(rows),'counterfactual targets')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
