"""Post-hoc measurement stress profile on the same simulated physics."""
import numpy as np

def repeats(t,q,dq,max_age):
    if (t.ndim!=1 or t.dtype.kind!='i' or not len(t) or (np.diff(t)<=0).any()
        or q.shape!=dq.shape or q.shape!=(len(t),16) or not np.isfinite([q,dq]).all()):
        raise ValueError('time axis')
    idx=np.empty(q.shape,dtype=np.int64)
    idx[0]=0
    fresh=(q[1:]!=q[:-1]) | (dq[1:]!=dq[:-1])
    for j,f in enumerate(fresh,1):
        if max_age is not None:f=f|(t[j]-t[idx[j-1]]>max_age)
        idx[j]=np.where(f,j,idx[j-1])
    return idx

def one(clip):
    from .speed_run import (HERE,observations,capture,AXES,kinematics,MS,STEP,digest,imugrid,block,
        sha,need,held,hypotheses)
    import json
    name,on,off,r,a,perm,gaps,_=clip
    info=next(c for c in json.loads((HERE/'正式/来源.json').read_text())['clips'] if c['clip']==name)
    t,x,_,_,it=observations(r,perm,on,off)
    w,ref,y,v,load,ts=capture(name,r,a,t)
    need(info['truth']==digest(ts,v,load),'base replay')
    # Use aligned native simulated samples from the verified history, never real sensor values.
    baseline=HERE.parents[1]/'task_p30w_s2r_hipphase/main/复演'/name/'m00.npz'
    with np.load(baseline,allow_pickle=False) as raw:
        h=raw['history']
        need(info['sr9']==digest(h,raw['mit']),'baseline')
    it=it[it.searchsorted(t[0])-1:it.searchsorted(t[-1])+1]
    stamps=a['t'][0]+np.arange(len(h))*STEP
    np.testing.assert_array_equal(y,held(stamps,h,t,STEP))
    sample=held(stamps,h,it,STEP)
    omega,xyzw=imugrid(t,it,np.c_[np.zeros((len(it),3)),sample[:,7:10],sample[:,[4,5,6,3]]])
    when=t>=on
    i,j=block(t,on,off,120)
    rows=[]
    for arm,limit in [('imu',0),('cap',6*MS),('held',None)]:
        ix=repeats(t,x[:,10:26],x[:,26:42],limit)
        lag=t[:,None]-t[ix]
        z=y.copy()
        z[:,3:7]=xyzw[:,[3,0,1,2]]
        z[:,7:10]=omega
        for k in (10,26):z[:,k:k+16]=y[ix,k+np.arange(16)]
        heights,variants,_=kinematics(w,AXES,z)
        for static in (False,True):
            estimate,low,d=hypotheses(heights+np.asarray(info['static_mm'])[None]*.001*static,variants)
            for meth in ('two','low','pair','screened'):
                e=estimate[meth]-v
                valid=when&np.isfinite(e).all(1)
                delta=e[j]-e[i]
                sel=np.isfinite(delta).all(1)
                rms=lambda vec:float(np.sqrt(np.mean(np.sum(vec**2,1)))) if len(vec) else None
                rows.append(dict(clip=name,kind=info['kind'],mode=arm,level=int(static),method=meth,
                    samples=when.sum(),held=(lag[when]>0).sum(),max_lag_ms=lag[when].max()/MS,
                    low_pair=np.sum(when&np.isfinite(d)),screened=np.sum(when&(d<=.1)),
                    valid=valid.sum(),speed_rms=rms(e[valid]),windows=len(i),valid_windows=sel.sum(),delta_rms=rms(delta[sel]),
                    source_sha256=sha(baseline)))
    return rows

def run(dest):
    from .speed_run import HERE,need,rec,ProcessPoolExecutor,get_context,dump
    need(dest.parent==HERE and not dest.exists(),'new table')
    jobs,_=rec.records()
    clips=[rec.extract(*j) for j in jobs]
    with ProcessPoolExecutor(5,mp_context=get_context('fork')) as pool:
        rows=[r for group in pool.map(one,clips) for r in group]
    need(len(rows)==192,'rows')
    dump(dest,rows)
    print(len(rows))

if __name__=='__main__':
    from pathlib import Path
    import sys
    run(Path(sys.argv[1]).resolve())
