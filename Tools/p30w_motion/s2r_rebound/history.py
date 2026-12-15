"""Explore leg tracking before the braking event from the sealed raw C recordings."""
from .checkpoint import *
from .real_source import cases,forecast,STEP,M,asof
from .real_run import digest
from s2r_obstruction.review import dump
from pathlib import Path
from tempfile import TemporaryDirectory
import tempfile
def run(folder):
    folder.mkdir()
    meta={e['clip']:e for e in read(HERE.parent/'real/正式/事件.csv')}
    rows=[];series=[];edges=[]
    for job in cases():
        clip,r,a,perm,_,_=job
        if clip=='D1':continue
        (e,),z,state=forecast(job)
        b=e['brake'];t0=e['on'];off=e['off'];tx=r['raw_target_send_ns']
        assert meta[clip]['forecast']==digest(z['history'],z['mit'])
        left=a['t'][0];clock=left+np.arange(len(z['history']))*STEP
        idx=np.flatnonzero((r["send_ns"]>=max(left,z["tick"][0],tx[0]))&(r['send_ns']<b+150*M))
        t=r['send_ns'][idx]
        assert np.max(np.diff(t))<=4*M and t[0]<t0-2000*M
        q=r['q'][idx][:,perm[:12]]
        h=asof(clock,z['history'],t,STEP)[:,10:22]
        actual=asof(tx,r['raw_target'][:,perm[:12],0],t,4*M)
        pred=asof(z['tick'],z['mit'],t,10*M)[:,:12,0]
        assert tuple(a['names'])[3]=='RR_hip_joint'
        for j,label in enumerate(a['names'][:12]):
            dq=h[:,j]-q[:,j];du=pred[:,j]-actual[:,j]
            def first(x):
                k=np.flatnonzero(np.convolve((abs(x)>.02).astype(int),np.ones(10,dtype=int),'valid')==10)
                return (t[k[0]]-t0)/M if len(k) else None
            edges.append(dict(clip=clip,joint=label,first_q_ms=first(dq),first_u_ms=first(du),
                 off_ms=(off-t0)/M,hold_ms=(b-t0)/M))
            for name,l,r1 in [('prepare',t0-500*M,t0),('early',t0,min(off,t0+200*M)),
                 ('running',t0,off),('before_zero',max(t0,off-100*M),off),
                 ('ramp',off,b),('before_hold',b-40*M,b),('hold',b,b+150*M)]:
                sl=(t>=l)&(t<r1)
                def rmse(x):return float(np.sqrt(np.mean(x[sl]**2)))
                rows.append(dict(clip=clip,joint=label,phase=name,n=sum(sl),q_mean=dq[sl].mean(),q_rmse=rmse(dq),
                    target_mean=du[sl].mean(),target_rmse=rmse(du),tracking_gap=rmse(dq-du)))
            if j==3:
                for i in range(len(t)):
                    series.append(dict(clip=clip,ns=t[i],from_start_ms=(t[i]-t0)/M,from_off_ms=(t[i]-off)/M,from_hold_ms=(t[i]-b)/M,
                      sim=h[i,j],measured=q[i,j],q_error=dq[i],sim_ref=pred[i,j],actual_ref=actual[i,j],target_error=du[i]))
    for key,values in [('偏移',rows),('首次',edges),('右后髋',series)]:dump(folder/(key+'.csv'),values)
    print(len(rows),len(edges),len(series))
if __name__=="__main__":run(Path(sys.argv[1]))
