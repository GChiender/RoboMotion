"""Partition a continuous D run at observed command and mode transitions."""
from pathlib import Path
import sys
import numpy as np
from . import chain,score
from .chain import require,MS,base,load,sha,table,CHECK

def rate(imu):
    q=imu[:,6:10]
    q=q/np.linalg.norm(q,axis=1,keepdims=True)
    x,y,z,w=q.T
    c=1-2*(x*x+y*y)
    s=2*(y*z+w*x)
    norm=c*c+s*s
    require(norm.min()>.8,'pitch singularity')
    return (s*imu[:,4]+c*imu[:,5])/norm

def angles(t,q,bounds):
    require(bounds[0]>=t[0] and bounds[-1]<=t[-1] and min(np.diff(t))>0,'coverage')
    y=score.yaw(q)
    return np.degrees(np.diff(np.interp(bounds-bounds[0],t-bounds[0],y)))

def integrate(t,y,bounds):
    knots=np.union1d(t[(t>bounds[0])&(t<bounds[-1])],bounds)
    val=np.interp(knots-bounds[0],t-bounds[0],y)
    result=np.r_[0.,np.cumsum((val[1:]+val[:-1])*.5e-9*np.diff(knots))]
    return np.degrees(np.diff(result[knots.searchsorted(bounds)]))

def segments(raw,args):
    a,b=args['t'][[0,-1]]
    t=raw['cmd_t']
    idx=np.flatnonzero((t>=a)&(t<=b)&np.diff(raw['cmd'][:,2]!=0,prepend=False))
    flags=t[idx].reshape(4,2)
    times=[a];tags=[('start','lead')]
    for (k,at),(on,off) in zip([*base.labels(raw,'D1').items(),*base.labels(raw,'D2').items()],flags,strict=True):
        times.extend([on,off,at,at+400*MS])
        tags.extend([(k,l) for l in ['active','ramp','stop','rest']])
    times.append(b)
    require(min(np.diff(times))>0,'overlapping')
    return np.array(times),tags

def run(root,out):
    out.mkdir()
    raw,args,_,_=chain.setup()
    bounds,tags=segments(raw,args)
    t=raw['raw_imu_send_ns']
    sl=slice(t.searchsorted(bounds[0])-1,t.searchsorted(bounds[-1])+1)
    t=t[sl]
    imu=raw['raw_imu'][sl]
    require(max(np.diff(t))<=10*MS,'IMU gap')
    real=angles(t,imu[:,6:10],bounds)
    gi=integrate(t,rate(imu),bounds)
    src=root/'连续'
    receipt=load(src/'回执.json')
    rows=[];totals=[]
    for arm in score.ALL:
        path=src/(arm+'.npz')
        require(sha(path)==receipt['hashes'][arm],'changed')
        with np.load(path) as data:
            pred=angles(data['t'],data['x'][:,[4,5,6,3]],bounds)
            aligned=score.aligned(raw,dict(data))
        err=pred-real
        require(abs(err.sum()-aligned['yaw'][-1])<.15,'angle convention')
        for j,(k,label) in enumerate(tags):
            rows.append(dict(branch=arm,event=k,phase=label,begin_ns=bounds[j],end_ns=bounds[j+1],
               duration_ms=(bounds[j+1]-bounds[j])/MS,meas=real[j],gyro=gi[j],est=pred[j],
               gyro_minus_meas=gi[j]-real[j],error=err[j],cum=err[:j+1].sum()))
        for tag in ('lead','active','ramp','stop','rest','all'):
            take=np.array([tag=='all' or k==tag for _,k in tags])
            totals.append(dict(branch=arm,phase=tag,n=sum(take),duration_ms=np.diff(bounds)[take].sum()/MS,
                    meas=real[take].sum(),gyro=gi[take].sum(),est=pred[take].sum(),error=err[take].sum(),
                    abs_sum=abs(err[take]).sum(),max_abs=max(abs(err[take])),abs_gyro=max(abs(gi[take]-real[take]))))
    table(out,'航向',rows);table(out,'航向分解',totals)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
