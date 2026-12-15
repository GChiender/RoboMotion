"""Conditional historical rollouts. Report proxy interventions are diagnostics only."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_blind.rear_geo import mj,s,flt,change,MODES,OLD,checked,g,e,p,q
from s2r_watch.fit_roll import evaluate,LABELS,NS
from .drive_fit import require,series,versions,evaluate as predict
from .drive_balance import constants,record,audit

def task(job):
    case,at,order,h,pair,lock,out,obs,full=job
    group='dev'if case in q.TRAIN else 'review'
    with np.load(checked(OLD/group/(case+'.npz')))as a,np.load(checked(OLD/group/(case+'_given.npz')))as z:
        prior=dict(a);prior.update(dict(z))
    with np.load(checked(OLD/group/(case+'_measured.npz')))as m:ref=dict(m)
    require(prior['at']==ref['at']==at and list(prior['order'])==list(order),'identity')
    engine=p.s.world();original=engine.world.model
    forward=p.y.f.forecast
    saved={};scores=[];axes=[];balances=[]
    seed=2*h['state'][-1,order[-4:],2]
    for given in (0,1):
        branch='a54'+('_given'if given else '')
        tape=prior[branch+'_tape'] if given else None
        def run(*args):return forward(*args,frozen=tape)
        def do():
            with patch.object(p.y.f,'forecast',run):
                return flt.candidate(engine,at,order,list(prior['axes']),prior['par'],h,prior['profile'],pair,prior['lag'],10.)
        for part in (('base','pole','free','innovation','effort')if given else ('base','pole','free')):
            require(change(engine,original,'a54')==.003,'depth')
            params=constants(engine.world)
            if part=='free':
                m=engine.world.model
                m.dof_frictionloss[engine.world.vi[-4:]]=0.
                mj.mj_setConst(m,mj.MjData(m))
            z,clip=record(engine.world,part,lock,seed,obs if part in ('innovation','effort') else None,do)
            if given:np.testing.assert_array_equal(z['tape'],tape)
            for col in ('dense','commands','loads','tape','balance'):
                if part=='base' and col!='balance':
                    np.testing.assert_array_equal(z[col],prior[branch+'_'+col])
                saved[f'{branch}_{part}_{col}']=z[col]
            key=dict(group=group,case=case,part=part)
            row,points=evaluate('a54',key,'full',given,z,ref,clip)
            scores.append(row);axes.extend(points)
            balances.extend(audit(dict(**key,given=given),z,obs,full,prior['par'],params))
    with (out/(case+'.npz')).open('xb')as f:np.savez_compressed(f,**saved)
    print(case,len(scores),flush=True)
    return scores,axes,balances

def launch(main,old,out):
    config=out/'响应冻结.json'
    frozen=json.loads(config.read_text())
    require(frozen['versions']==versions() and frozen['grid']==e.sha(out/'响应搜索.csv'),'version')
    lock=frozen['selection']
    tasks=[];quality=[];inputs={}
    for k,r,j,order,path in q.events(main,old):
        if k not in q.TRAIN+q.REVIEW:continue
        at=r['target_board_ns'][j]
        lag,err,phase,pair,profile,h=s.prefix(s.history.cut(r,at),at,order)
        folder=OLD/('dev'if k in q.TRAIN else 'review')
        with np.load(checked(folder/(k+'.npz')))as z:
            np.testing.assert_array_equal(z['lag'],lag)
            np.testing.assert_array_equal(z['profile'],profile)
        inputs[k]=dict(sha=e.sha(path),at=int(at),lag=lag.tolist())
        full={}
        with np.load(checked(folder/(k+'_measured.npz')))as x:
            np.testing.assert_array_equal(x['ref'],r['target'][q.ids(r,j)][:,order,:6])
            for tag in ('imu','state'):
                stamps=r[tag+'_board_ns']-at
                take=(stamps>0)&(stamps<=200*NS)
                actual=r[tag][take]
                np.testing.assert_array_equal(x[tag+'_ns'],stamps[take])
                np.testing.assert_array_equal(x[tag],actual if tag=='imu'else actual[:,order])
                mask=(stamps>=-10*NS)&(stamps<=210*NS)
                full[tag+'_ns']=stamps[mask]
                full[tag]=r[tag][mask]if tag=='imu'else r[tag][mask][:,order]
        with np.load(checked(folder/(k+'_given.npz')))as old_tape:
            clock=r['target_board_ns']
            stamps=at+p.td[:-1,None]-lag[None,:]*s.T
            idx=clock.searchsorted(stamps,'right')-1
            require(idx.min()>=0 and (stamps-clock[idx]).max()<4*NS,'MIT coverage')
            expect=r['target'][idx,order,:6]
            for mode in MODES:np.testing.assert_array_equal(expect,old_tape[mode+'_given_tape'])
        obs=series(r,order,lag,at,-10,210)
        for lo,hi in ((-1000,0),(0,50),(50,80),(80,200),(0,200)):
            t,u,y=series(r,order,lag,at,lo,hi)
            for i,name in enumerate(LABELS):
                stats=predict([(t,u[:,i:i+1],y[:,i:i+1])],lock['gain'],lock['tau_ms'])
                quality.append(dict(group='dev'if k in q.TRAIN else 'review',case=k,axis=name,
                            start_ms=lo,end_ms=hi,**stats))
        tasks.append((k,at,order,h,pair,lock,out,obs,full))
    require(len(tasks)==8,'events')
    e.table(out/'报告误差.csv',quality)
    rows=[];axes=[];balances=[]
    with ProcessPoolExecutor(3)as pool:
        for values,points,traces in pool.map(task,tasks):
            rows.extend(values);axes.extend(points);balances.extend(traces)
    require(len(rows)==64 and len(axes)==1216 and len(balances)==768,'rollouts')
    e.table(out/'转向对照.csv',rows)
    e.table(out/'转向逐轴.csv',axes)
    e.table(out/'轴向平衡.csv',balances)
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
    e.write(out/'回执.json',dict(rollouts=len(rows),autonomous=24,given=24,diagnostic=16,exact_previous=16,
        inputs=inputs,files={k.name:e.sha(k)for k in sorted(out.iterdir())if k.suffix in ('.csv','.json','.npz')}))
if __name__=='__main__':launch(*map(Path,sys.argv[1:]))
