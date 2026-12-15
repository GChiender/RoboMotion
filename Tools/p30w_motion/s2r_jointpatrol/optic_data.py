"""Authenticated JPEG/gyro replay plus frozen bearing-pair metrics, no source mutations."""
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from s2r_reserve.cam_math import mount,ray,estimate
from s2r_refuge import optic_source as prior
from s2r_refuge.optic_math import corrections,integrate
from .optic_math import GRID,fit,reason

CAMS=('video0','video2')
CLOCKS=('raw','smooth')


def build(d,period,model,frames):
    side=d['cam']
    event=d['event']
    t=d['t']
    correction=corrections(d['history'][0],d['history'][1],d['idx'],period,21,d['history'][4])
    table={}
    for kind,adj in zip(CLOCKS,(np.zeros(len(t)),correction)):
        tt=t+adj
        ok=np.isfinite(tt[:-1]+tt[1:])
        ref=np.full((len(tt)-1,len(GRID),3),np.nan)
        a=(tt[:-1][ok,None]+GRID).ravel()
        b=(tt[1:][ok,None]+GRID).ravel()
        ref[ok]=np.degrees(d['integral'](a,b)).reshape(-1,len(GRID),3)
        check=integrate(d['g'],d['w'],tt[:-1][ok]+11,tt[1:][ok]+11)
        np.testing.assert_allclose(ref[ok,31,:],check,rtol=0,atol=1.e-9)
        table[kind]=ref
    folder='开发' if event=='D1' else '复验'
    with np.load(prior.LENS/folder/'角点.npz',allow_pickle=False) as z:
        tracks=z[event+side]
    f,k,u,v,w,_,readout=model[side,'clock']
    prior.require(readout==0,'fixed camera')
    rot=mount(side,[u,v,w])
    out={}
    for j,q in enumerate(d['seq'][1:]):
        n=int(q)
        row=frames[event,side,n];start=frames[event,side,n-1]
        meta=prior.src.segment(event[0],side,int(row['segment']))[int(row['idx'])]
        wait=meta['board_dequeue_mono_ns']-meta['v4l2_mono_ns']
        prior.require(wait==int(row['dequeue_ns']) and wait>=0,'dequeue time')
        a=tracks[tracks[:,0]==j]
        p=ray(a[:,1:3],f,k)@rot
        r=ray(a[:,3:5],f,k)@rot
        out[n]=dict(begin=int(start['board_ns']),end=int(row['board_ns']),delay=wait*1.e-6,
                    shift=correction[j:j+2],points=len(p),z=d['z'][j],a=p,b=r,
                    raw=table['raw'][j],smooth=table['smooth'][j])
    return out


def values(row,name,vec):
    for i,axis in enumerate('xyz'):row[name+'_'+axis]=None if vec is None else float(vec[i])


def record(event,n,pair):
    r=dict(event=event,end_seq=n)
    for label,d in zip(('rear','front'),pair):
        for name in ('begin','end','delay','points'):
            r[label+'_'+name]=d[name] if d is not None else None
    gaps=None if None in pair else [(pair[0][k]-pair[1][k])*1.e-6 for k in ('begin','end')]
    r['start_skew_ms'],r['end_skew_ms']=gaps or [None,None]
    r['status']='unmatched' if gaps is None else reason(gaps,[v['points'] for v in pair],[v['shift'] for v in pair])
    r.update(condition=None,median_ray_residual=None,scale_proxy=None)
    labels=('rear','front','mean','joint','nuisance','raw','smooth','rear_gyro','front_gyro','translation')
    for key in labels:values(r,key,None)
    if r['status']!='ok':return r,None
    if not np.isfinite([v['z'] for v in pair]).all():
        r['status']='single_degenerate'
        return r,None
    a=[v['a'] for v in pair]
    b=[v['b'] for v in pair]
    try:
        plain=fit(a,b,False)[0]
        w,d,cond,res=fit(a,b)
    except ValueError as exc:
        if str(exc)!='degenerate':raise
        r['status']='joint_degenerate'
        return r,None
    r.update(condition=cond,median_ray_residual=res,scale_proxy=float(np.linalg.norm(d)))
    obs=np.stack([m['z'] for m in pair])
    ref=np.stack([[v[k] for v in pair] for k in CLOCKS])
    prior.require(np.isfinite(ref).all(),'bad query')
    locked=ref[:,:,31,:]
    mean=obs.mean(0)
    for key,vec in zip(labels,(*obs,mean,plain,w,*locked.mean(1),*locked[0],d)):
        values(r,key,vec)
    data=dict(event=event,seq=n,obs=obs,ref=ref,mean=mean,joint=plain,nuisance=w,d=d,a=a)
    return r,data


def read():
    data,meta=prior.read()
    rows={(r['event'],r['camera'],int(r['seq'])):r for r in prior.src.load(prior.OLD/'原帧.csv')}
    model=prior.cam_fit.locked(prior.LENS)
    frames={(q['event'],q['cam']):build(q,meta['period_ms'],model,rows) for q in data}
    out=[];valid=[]
    for event in prior.EVENTS:
        arms=[frames[event,cam] for cam in CAMS]
        for seq in sorted(set(arms[0])|set(arms[1])):
            row,x=record(event,seq,[a.get(seq) for a in arms])
            out.append(row)
            if x is not None:valid.append(x)
    prior.require(len(out)==707 and sum(len(a) for a in frames.values())==1413,'inventory')
    meta['status']=dict(Counter(r['status'] for r in out))
    return out,valid,meta


def synthetic(rows):
    """Known rotations. A shared translation term does not identify scale."""
    out=[]
    for case,z0,z2,dy,split in [('pure',2.,2.,0.,0.),('equal',2.,2.,.02,0.),
                    ('near_rear',1.,5.,.02,0.),('near_front',5.,1.,.02,0.),
                    ('inconsistent',2.,2.,0.,.30)]:
        for item in [x for x in rows if x['event']=='D1'][::10]:
            a=item['a']
            b=[]
            for rays,distance,offset in zip(a,(z0,z2),(split,-split)):
                rot=Rotation.from_rotvec(np.radians([0.,0.,6.+offset])).as_matrix()
                moved=(rays*distance-[0.,dy,0.])@rot
                b.append(moved/np.linalg.norm(moved,axis=1)[:,None])
            mono=[np.degrees(estimate(u,v,np.eye(3))) for u,v in zip(a,b)]
            m=np.mean(mono,axis=0)
            w,t,cond,res=fit(a,b)
            out.append(dict(case=case,seq=item['seq'],rear_m=z0,front_m=z2,
                            shift_m=dy,split_deg=split,mean_z_error=float(m[2]-6),
                            nuisance_z_error=float(w[2]-6),scale_proxy=float(np.linalg.norm(t)),
                            condition=cond,residual=res))
    return out
