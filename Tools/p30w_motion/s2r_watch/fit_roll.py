"""Frozen-geometry contrast on autonomous prefixes and a separate measured MIT tape."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_blind.rear_geo import s,flt,change,MODES,OLD,checked,g
from .fit_support import p,e,q,require,NS,LABELS,fit_model,SOURCE,INDEX

def evaluate(model,key,pose,given,z,ref,clip):
    pred=z['dense'];x=ref['state'];t=ref['state_ns'];it=ref['imu_ns']
    leg=g.sample(p.td,pred[:,10:22],t)-x[:,:12,0]
    speed=g.sample(p.td,pred[:,38:42],t)
    wheel=speed-x[:,12:,1]
    gyro=g.sample(p.td,pred[:,7:10],it)-ref['imu'][:,3:6]
    diff=z['commands']-ref['ref']
    col=dict(**key,model=model,pose=pose,given=int(given))
    keep=(t>50*NS)&(t<=80*NS)
    rr=(t>20*NS)&(t<=40*NS)
    contact=np.flatnonzero(z['loads'][:,3,0]>1)
    metrics=dict(**col,wheel=s.RMS(wheel),gyro=s.RMS(gyro),leg=s.RMS(leg),
                first=int((abs(diff[0])<=s.TOL).all()),later=int((abs(diff[1:])<=s.TOL).all((1,2)).sum()),
                mit=s.RMS(diff[1:,:12,0]),clip=clip,RR_contact_ms=None if not len(contact)else contact[0]*.5,
                RL50=s.RMS(wheel[keep,2]),RR20=s.RMS(wheel[rr,3]),
                RL_min=speed[keep,2].min(),RL_real_min=x[keep,14,1].min(),
                **dict(zip((*LABELS,'wx','wy','wz'),np.sqrt(np.mean(wheel**2,axis=0)).tolist()+np.sqrt(np.mean(gyro**2,axis=0)).tolist())))
    axes=[]
    for i,(axis,seq) in enumerate(zip([*ref['axes'],'wx','wy','wz'],[*leg.T,*wheel.T,*gyro.T],strict=True)):
        limit=.02 if i<12 else .15 if i<16 else .05
        axes.append(dict(**col,axis=axis,n=len(seq),rmse=s.RMS(seq),peak=abs(seq).max(),unit='rad' if i<12 else 'rad/s',
                      screen=int(s.RMS(seq)<=limit)))
    return metrics,axes

def task(job):
    case,at,order,h,pair,lock,out=job
    group='dev'if case in q.TRAIN else 'review'
    with np.load(checked(OLD/group/(case+'.npz')))as a,np.load(checked(OLD/group/(case+'_given.npz')))as z:
        prior=dict(a);prior.update(dict(z))
    with np.load(checked(OLD/group/(case+'_measured.npz')))as m:ref=dict(m)
    require(prior['at']==ref['at']==at and list(prior['order'])==list(order),'identity')
    frozen=SOURCE/(case+'.npz')
    require(e.sha(frozen)==json.loads((SOURCE/'几何.json').read_text())['files'][frozen.name],'prior changed')
    with np.load(frozen) as cache:old=dict(cache)
    engine=p.s.world();original=engine.world.model
    forward=p.y.f.forecast
    saved={};scores=[];axes=[]
    for model in MODES:
        for part in ('original','radius','calf'):
            require(change(engine,original,model)==.003,'depth')
            fit_model(engine.world.model,part,lock['effective_radius_m'],lock['calf_reference_rad'])
            key=dict(group=group,case=case,part=part)
            for pose in ('full','acc'):
                params=np.array(lock['pose'][pose])
                if case in q.C:params[4:]=params[2:4]
                if pose=='full':np.testing.assert_array_equal(params,prior['par'])
                for given in (0,1):
                    branch=model+('_given' if given else '')
                    tape=prior[branch+'_tape']if given else None
                    def run(*args):return forward(*args,frozen=tape)
                    with patch.object(p.y.f,'forecast',run):
                        z,clip=flt.candidate(engine,at,order,list(prior['axes']),params,h,prior['profile'],pair,prior['lag'],10.)
                    if given:np.testing.assert_array_equal(z['tape'],tape)
                    for col in ('dense','commands','loads','tape'):
                        if pose=='full' and part!='calf':
                            tag=int(part=='radius')
                            np.testing.assert_array_equal(z[col],old[f'{branch}_{tag}_{col}'])
                        saved[f'{branch}_{part}_{pose}_{col}']=z[col]
                    row,points=evaluate(model,key,pose,given,z,ref,clip)
                    scores.append(row);axes.extend(points)
    with (out/(case+'.npz')).open('xb')as f:np.savez_compressed(f,**saved)
    print(case,len(scores),flush=True)
    return scores,axes

def launch(main,old,out):
    config=out/'静态映射.json'
    lock=json.loads(config.read_text())
    require(e.sha(SOURCE/'几何.json')==INDEX and e.sha(config)==json.loads((out/'支撑.json').read_text())['index'],'frozen')
    require(lock['code']=={a.name:e.sha(a)for a in sorted(Path(__file__).parent.glob('fit_*.py'))},'version')
    tasks=[]
    for k,r,j,order,path in q.events(main,old):
        if k not in q.TRAIN+q.REVIEW:continue
        at=r['target_board_ns'][j]
        lag,err,phase,pair,profile,h=s.prefix(s.history.cut(r,at),at,order)
        folder=OLD/('dev'if k in q.TRAIN else 'review')
        with np.load(checked(folder/(k+'.npz')))as z:
            np.testing.assert_array_equal(z['lag'],lag)
            np.testing.assert_array_equal(z['profile'],profile)
        with np.load(checked(folder/(k+'_measured.npz')))as x:
            np.testing.assert_array_equal(x['ref'],r['target'][q.ids(r,j)][:,order,:6])
            for tag in ('imu','state'):
                stamps=r[tag+'_board_ns']-at
                take=(stamps>0)&(stamps<=200*NS)
                actual=r[tag][take]
                np.testing.assert_array_equal(x[tag+'_ns'],stamps[take])
                np.testing.assert_array_equal(x[tag],actual if tag=='imu'else actual[:,order])
        with np.load(checked(folder/(k+'_given.npz')))as old_tape:
            clock=r['target_board_ns']
            stamps=at+p.td[:-1,None]-lag[None,:]*s.T
            idx=clock.searchsorted(stamps,'right')-1
            require(idx.min()>=0 and (stamps-clock[idx]).max()<4*NS,'MIT coverage')
            expect=r['target'][idx,order,:6]
            for mode in MODES:np.testing.assert_array_equal(expect,old_tape[mode+'_given_tape'])
        tasks.append((k,at,order,h,pair,lock,out))
    require(len(tasks)==8,'events')
    rows=[];axes=[]
    with ProcessPoolExecutor(4)as pool:
        for values,points in pool.map(task,tasks):
            rows.extend(values);axes.extend(points)
    require(len(rows)==192 and len(axes)==3648,'rollouts')
    e.table(out/'转向对照.csv',rows)
    e.table(out/'转向逐轴.csv',axes)
    totals=[]
    groups=('group','part','model','pose','given')
    def select(source,key):return [a for a in source if tuple(a[n]for n in groups)==key]
    for key in sorted({tuple(r[n]for n in groups)for r in rows}):
        subset=select(rows,key);points=select(axes,key)
        require(len(subset)==4 and len(points)==76,'count')
        row=dict(zip(groups,key))
        for name in ('wheel','gyro','leg','mit','RL50','RR20',*LABELS,'wx','wy','wz'):
            row[name]=np.mean([a[name]for a in subset])
        for name in ('first','later','clip'):row[name]=sum(a[name]for a in subset)
        for name,end in [('leg',('hip_joint','thigh_joint','calf_joint')),('wheel','foot_joint'),
                         ('RL','RL_foot_joint'),('gyro',('wx','wy','wz'))]:
            row[name+'_ok']=sum(r['screen']for r in points if r['axis'].endswith(end))
        totals.append(row)
    e.table(out/'组间.csv',totals)
    e.write(out/'回执.json',dict(rollouts=len(rows),autonomous=96,given=96,exact_previous=64,
                files={k.name:e.sha(k)for k in sorted(out.iterdir())if k.suffix in ('.csv','.json','.npz')}))

if __name__=='__main__':launch(*map(Path,sys.argv[1:]))
