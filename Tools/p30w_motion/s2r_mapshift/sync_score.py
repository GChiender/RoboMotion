"""Block sensitivity and interval-sum diagnostics for matched optical and IMU data."""
import numpy as np
from .sync_math import choose,runs,GRID
def ids(seq):return [(r['event'],r['rear_seq'],r['front_seq']) for r in seq]
def windows(seq,n,sliding):
    return [part[k:k+n] for part in runs(ids(seq))
            for k in range(0,len(part)-n+1,1 if sliding else n)]

def resample(cost,labels,which,mode='block'):
    """Resample paired cameras together. Whole actions also preserve all internal time gaps."""
    if mode=='event':
        parts=[[i for i,k in enumerate(labels) if k[0]==e] for e in dict.fromkeys(k[0] for k in labels)]
    elif mode=='block':parts=runs(labels,10)
    else:raise ValueError('mode')
    size=len(parts)
    row=dict(blocks=size,low_ms=None,high_ms=None,low_gain=None,high_gain=None)
    if size<2:return row
    w=np.random.default_rng(68031).multinomial(size,np.full(size,1/size),size=2000)
    sums=np.asarray([cost[p].sum(0) for p in parts])
    curves=np.sqrt((w@sums)/(w@np.array(list(map(len,parts))))[:,None])
    mins=GRID[curves.argmin(1)]
    change=curves[:,31]-curves[:,which+20]
    lo,hi=np.percentile(mins,[2.5,97.5],method='nearest')
    c,d=np.percentile(change,[2.5,97.5])
    return dict(blocks=size,low_ms=int(lo),high_ms=int(hi),low_gain=float(c),high_gain=float(d))

def gap(seq):
    return np.array([x['gyro']-x['obs'][:,None,:] for x in seq])

def loss(seq):
    return np.square(gap(seq)).sum(3).mean(1)

def score(seq,which):
    d=gap(seq)[:,:,which+20,:]
    angle=np.linalg.norm(d,axis=2)
    z=d[:,:,2].mean(1)
    return dict(rmse=float(np.mean(angle**2)**.5),rear=float(np.mean(angle[:,0]**2)**.5),
      front=float(np.mean(angle[:,1]**2)**.5),z_bias=float(z.mean()),z_rmse=float(np.mean(z**2)**.5),
      z_peak=float(max(abs(z))),z_p95=float(np.percentile(abs(z),95)))

def parts(ok):
    return [('active',[r for r in ok if r['signed']]),('all',ok),
            ('left',[r for r in ok if r['signed']==1]),('right',[r for r in ok if r['signed']==-1]),
            ('max10',[r for r in ok if r['signed'] and r['skew_ms']<=10]),
            ('timely',[r for r in ok if r['signed'] and not r['rear_gap'] and not r['front_gap']
                      and not r['rear_camera_late'] and not r['front_camera_late']]),
            ('zero',[r for r in ok if not r['signed'] and r['command'] is not None])]

def frame_drift(seq,choice,phase,group):
    details=[];summary=[]
    for clock in dict.fromkeys((0,11,choice)):
        residual=gap(seq)[:,:,clock+20,2]
        for size in (5,10,30,60):
            for sliding in (False,True):
                subset=windows(seq,size,sliding)
                tag=dict(phase=phase,group=group,clock=clock,intervals=size,slide=int(sliding))
                if subset:
                    delta=residual[subset].sum(1)
                    signed=delta.mean(1);ab=np.abs(signed)
                    summary.append(dict(**tag,n=len(signed),median=np.median(ab),p95=np.percentile(ab,95),
                        peak=max(ab),rear_p95=np.percentile(abs(delta[:,0]),95),front_p95=np.percentile(abs(delta[:,1]),95),
                        over06=int(sum(ab>.6)),over3=int(sum(ab>3))))
                    if group=='active' and not sliding:
                        for ii,v,z in zip(subset,delta,signed):
                            a,b=seq[ii[0]],seq[ii[-1]]
                            details.append(dict(**tag,event=a['event'],first=a['rear_seq']-1,last=b['rear_seq'],
                             duration_ms=(b['rear_b']-a['rear_a'])/1e6,rear=v[0],front=v[1],mean=z))
    return details,summary
