"""Check velocity integration against this recording's non-clipped q, with no future data for control."""
from pathlib import Path
import sys
import numpy as np
from .routes import require,sha,write,TEST
from s2r_dispatch.collate import csv_out


def main(data,out):
    out.mkdir()
    with np.load(data) as z:
        ids=[list(z['joint_names']).index(k+'_foot_joint') for k in ['FL','RL','FR','RR']]
        t=z['send_ns'];q=z['q'][:,ids];v=z['dq'][:,ids]
        tgt=z['target'][:,ids]
        eligible=(z['target_valid'] & z['cmd_valid'] & (z['cmd']==0).all(1)
                  & (tgt[:,:,1]==0).all(1) & (tgt[:,:,4]==5).all(1))
    dt=np.diff(t)*1.e-9
    rows=[];stats=[]
    for n in (200,1000):
        for leg,name in enumerate(('FL','RL','FR','RR')):
            for begin in range(0,len(t)-n,n):
                s=slice(begin,begin+n+1)
                times=t[s]
                delta=dt[begin:begin+n]
                if not (delta.min()>=.0015 and delta.max()<=.0025):continue
                speed=v[s,leg]
                quiet=bool(eligible[s].all() and (abs(v[begin:begin+41:10]).max()<=.15))
                valid=bool(abs(q[s,leg]).max()<12.49)
                local=speed[::10]
                vel=np.where(abs(local)<=.002,0.,local)
                pred=.01*(vel[:-1]+vel[1:]).sum()
                full=np.sum(.5*delta*(speed[1:]+speed[:-1]))
                truth=float(q[begin+n,leg]-q[begin,leg]) if valid else None
                rows.append(dict(axis=name,begin=begin,nominal_ms=n*2,actual_ms=(times[-1]-times[0])/1.e6,
                  quiet=int(quiet),valid=int(valid),peak=abs(speed).max(),true_dq=truth,estimate=pred,
                  full=full,error=pred-truth if valid else None,full_error=full-truth if valid else None))
            for kind in (0,1):
                a=[r for r in rows if r['axis']==name and r['nominal_ms']==2*n and r['quiet']==kind]
                b=[r for r in a if r['valid']]
                if not b:continue
                err=np.array([r['error'] for r in b])
                stats.append(dict(axis=name,ms=n*2,quiet=kind,n=len(b),clipped=len(a)-len(b),
                    nonzero=sum(abs(r['true_dq'])>.002 for r in b),
                    rmse=np.sqrt(np.mean(err**2)),worst=np.max(abs(err)),
                    full_rmse=np.sqrt(np.mean([r['full_error']**2 for r in b]))))
    require(np.isfinite([r['rmse'] for r in stats]).all(),'increment')
    csv_out(out/'逐窗.csv',rows)
    csv_out(out/'误差.csv',stats)
    write(out/'输入.json',dict(input=sha(data),script=sha(Path(__file__)),plan=sha(TEST/'relative.md'),ids=ids))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
