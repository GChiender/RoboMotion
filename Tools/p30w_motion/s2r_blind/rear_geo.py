"""Supplementary static geometry sensitivity, no change to URDF."""
import numpy as np
from .rear_state import require

def effective(h,z):
    h,z=np.asarray(h,float),np.asarray(z,float)
    require(h.shape==z.shape==(4,) and np.isfinite(h).all() and (np.abs(z)<1).all(),'support')
    return (h-h.mean())/np.sqrt(1-z*z)

import csv,json,sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from s2r_rgb import contact_static as static
from s2r_impact.axle_roll import q,p,b,e,s,flt,score,change
from .rear_state import MODES,LABELS,NS
from .rear_roll import PLAN,OLD,checked,mj,g

def estimate(o,main,old,out):
    source=o/'原厂策略闭环/坡度辨识01'
    freeze=source/'冻结.json'
    require(e.sha(freeze)==p.y.gravity_run.FIXED,'source')
    file=source/'开发/静止窗.csv'
    require(e.sha(file)==json.loads(freeze.read_text())['window'],'windows')
    with file.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    require({r['name']for r in rows}=={'D1','CL2','CR1'} and len(rows)==52,'static set')
    geom=static.Geometry(p.s.world().world.model)
    require([geom.m.geom(i).name[:2]for i in geom.geoms]==list(static.LEGS),'geometry')
    details=[];poses={}
    for name in ('D1','CL2','CR1'):
        r=q.load(main if name=='D1' else old/(q.C[name]+'.npz'),name=='D1')
        t=r['state_board_ns']
        for sample in rows:
            if sample['name']!=name:continue
            i,j=t.searchsorted([int(sample['start']),int(sample['end'])])
            require(j-i==int(sample['joint']) and np.diff(t[i:j]).max()<=4*NS,'span')
            x=r['state'][i:j]
            require(np.abs(x[:,:,1]).max()<.05 and (x[:,:,5]==4096).all() and not x[:,:,6].any(),'state')
            pts,ax=geom(np.median(x[:,:,0],axis=0))
            normal,extent=static.plane(pts,ax)
            h=static.relative(pts@normal,ax@normal)
            require(abs(extent*1000-float(sample['plane_mm']))<1e-8,'old geometry')
            delta=effective(h,ax@normal)[[0,2,1,3]]
            details.append(dict(name=name,pose=sample['pose'],start=sample['start'],span_mm=extent*1000,
                          **dict(zip(LABELS[:4],1000*delta))))
            poses.setdefault(sample['pose'],[]).append(delta)
    require(len(poses)==6 and len(details)==52,'coverage')
    radius=np.mean([np.mean(a,axis=0)for a in poses.values()],axis=0)
    e.table(out/'静态.csv',details)
    evidence=dict(poses={k:np.mean(v,axis=0).tolist()for k,v in poses.items()},offset_m=radius.tolist(),
            order=LABELS[:4],window=e.sha(file),source=e.sha(freeze),static=e.sha(out/'静态.csv'),
            plan=e.sha(PLAN.with_name('geometry.md')),code=e.sha(Path(__file__)))
    e.write(out/'静态.json',evidence)
    print('offset_mm',1000*radius,flush=True)
    return radius

def apply(m,delta):
    for ax,offset in zip(LABELS[:4],delta,strict=True):
        geom=m.geom(ax+'_foot_0')
        j=geom.id
        require(geom.size[0]==static.RADIUS and geom.size[1]==static.HALF,'geometry')
        geom.size[0]+=offset
        m.geom_aabb[j,3:5]=geom.size[0]
        m.geom_rbound[j]=np.linalg.norm(geom.size[:2])
    mj.mj_setConst(m,mj.MjData(m))

def task(job):
    case,at,order,h,pair,delta,out=job
    group='dev' if case in q.TRAIN else 'review'
    folder=OLD/group
    with np.load(checked(folder/(case+'.npz')))as a,np.load(checked(folder/(case+'_given.npz')))as z:
        prior=dict(a);prior.update(dict(z))
    par=prior['par'];lag=prior['lag'];names=list(prior['axes'])
    with np.load(checked(folder/(case+'_measured.npz')))as m:ref=dict(m)
    require(prior['at']==ref['at']==at and list(prior['order'])==list(order),'identity')
    engine=p.s.world();source=engine.world.model
    forward=p.y.f.forecast
    saved={};rows=[];axes=[]
    for mode in MODES:
        for sign in (0,1,-1):
            require(change(engine,source,mode)==.003,'depth')
            if sign:apply(engine.world.model,delta*sign)
            for suffix in ('','_given'):
                branch=mode+suffix
                tape=prior[branch+'_tape'] if suffix else None
                def run(*args):return forward(*args,frozen=tape)
                with patch.object(p.y.f,'forecast',run):
                    z,clip=flt.candidate(engine,at,order,names,par,h,prior['profile'],pair,lag,10.)
                if suffix:np.testing.assert_array_equal(z['tape'],tape)
                for col in ('dense','commands','loads','tape'):
                    if not sign:np.testing.assert_array_equal(z[col],prior[branch+'_'+col])
                    saved[f'{branch}_{sign}_{col}']=z[col]
                d=z['dense'];x=ref['state'];t=ref['state_ns'];it=ref['imu_ns']
                comps=g.sample(p.td,d[:,10:22],t)-x[:,:12,0]
                speed=g.sample(p.td,d[:,38:42],t)
                wheel=speed-x[:,12:,1];imu=g.sample(p.td,d[:,7:10],it)-ref['imu'][:,3:6]
                diff=z['commands']-ref['ref']
                col=dict(group=group,case=case,mode=mode,given=int(bool(suffix)),sign=sign)
                key=lambda lo,hi:(t>lo*NS)&(t<=hi*NS)
                contact=np.flatnonzero(z['loads'][:,3,0]>1)
                rows.append(dict(**col,wheel=s.RMS(wheel),gyro=s.RMS(imu),leg=s.RMS(comps),
                        first=int((abs(diff[0])<=s.TOL).all()),later=int((abs(diff[1:])<=s.TOL).all((1,2)).sum()),
                        mit=s.RMS(diff[1:,:12,0]),clip=clip,RR_contact_ms=None if not len(contact)else contact[0]*.5,
                        RL50=s.RMS(wheel[key(50,80),2]),RR20=s.RMS(wheel[key(20,40),3]),
                        **dict(zip(LABELS,np.sqrt(np.mean(wheel**2,axis=0)).tolist()+np.sqrt(np.mean(imu**2,axis=0)).tolist()))))
                for axis,seq in zip(names+['wx','wy','wz'],[*comps.T,*wheel.T,*imu.T],strict=True):
                    axes.append(dict(**col,axis=axis,n=len(seq),rmse=s.RMS(seq),peak=abs(seq).max()))
    with (out/(case+'.npz')).open('xb')as f:np.savez_compressed(f,**saved)
    print(case,flush=True)
    return rows,axes

def launch(o,main,old,out):
    out.mkdir()
    delta=estimate(o,main,old,out)
    tasks=[]
    for k,r,j,order,path in q.events(main,old):
        if k not in q.TRAIN+q.REVIEW:continue
        at=r['target_board_ns'][j]
        lag,err,phase,pair,profile,h=s.prefix(s.history.cut(r,at),at,order)
        with np.load(checked(OLD/('dev'if k in q.TRAIN else 'review')/(k+'.npz')))as z:
            np.testing.assert_array_equal(z['lag'],lag)
            np.testing.assert_array_equal(z['profile'],profile)
        tasks.append((k,at,order,h,pair,delta,out))
    require(len(tasks)==8,'events')
    rows=[];axes=[]
    with ProcessPoolExecutor(4)as pool:
        for values,points in pool.map(task,tasks):
            rows.extend(values);axes.extend(points)
    require(len(rows)==96 and len(axes)==1824,'rollouts')
    e.table(out/'等效轮高.csv',rows)
    e.table(out/'轮高逐轴.csv',axes)
    e.write(out/'几何.json',dict(rollouts=len(rows),files={k.name:e.sha(k)for k in sorted(out.iterdir())}))

if __name__=='__main__':launch(*map(Path,sys.argv[1:]))
