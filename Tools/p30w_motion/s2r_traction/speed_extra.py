"""Fixed clock sanity checks and slip lower bound with no force feedback."""
from pathlib import Path
import sys,json
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r_contact.history import classify
from .speed_sim import free,bare,load_raw,geom,sha,require,write
from .speed_eval import b,pair_bounds


def timeline(t,n):
    return b.epochs(t,t[0],t[-1],n)


def compare(use,force,lower,speed):
    valid=np.isfinite(lower)
    wrong=valid&(use&~force).any(axis=1)
    above=lower>.05
    actual=np.max(speed*force*use,axis=1)
    return dict(pairs=int(sum(valid)),invalid=int(sum(wrong)),over50=int(sum(above)),
             unsupported50=int(sum(above&wrong)),false50=int(sum(above&(actual<=.05))),
             n_start=len(use),outside=int(sum(lower>actual+1e-10)))


def check(job):
    src,old,obs,out,name=job
    x=b.load(src,name)
    params=json.loads((obs/'plan.json').read_text())['wheel']
    bot,par=b.model(params,'sr9')
    z=dict(np.load(obs/(name+'.npz')))
    np.testing.assert_array_equal(z['t'],x['t'])
    rows=[]
    for n in (16,100):
        idx=timeline(x['t'],n)
        e={'indices':idx,'t':x['t'][idx]}
        for mode in ['zero','leak','z']:
            def segment(i):
                with patch.object(b,'estimate',lambda m,d:z[mode][i]):
                    return b.segment(bot,par,x,i,n,mode!='zero',False)
            results=[segment(i) for i in idx]
            d=b.join(results)
            if mode=='zero' and n==100:
                with np.load(old/(name+'_zero_fit1.npz')) as past:
                    for k in d:np.testing.assert_array_equal(d[k],past[k])
            e.update({mode+'_'+k:d[k] for k in ['q_or_v_error','gyro_error','tilt','initial_xyz_rate','yaw_error']})
            e.update(ns=d['ns'],imu_ns=d['imu_ns'],label=d['label'])
            y=d['q_or_v_error'][:,b.W]
            row=dict(source=name,steps=n,method=mode,windows=len(idx),skipped_tail=len(x['t'])-1-n*len(idx))
            for key,values in [('wheel',y),('leg',d['q_or_v_error'][:,b.LEGS]),('gyro',d['gyro_error']),
                     ('yaw',d['yaw_error']),('tilt',d['tilt']),('high',y[d['label']==1])]:
                row[key+'_n']=values.size
                row[key]=float(np.mean(values**2)**.5)
            rows.append(row)
        with (out/(name+'_'+str(n)+'.npz')).open('xb') as f:np.savez_compressed(f,**e)
    print(name,'regular matched',flush=True)
    return rows


def support(job):
    group,raw,prior,sim,obs,out=job
    old=dict(np.load(prior/f'g{group}_hold.npz'))
    z=dict(np.load(sim/f'sim{group}.npz'))
    k=dict(np.load(obs/f'观测{group}.npz'))
    guard=json.loads((prior/'freeze.json').read_text())['guard_us']
    runner=free(bare(load_raw(raw)),old['board'],guard,'hold')
    m=runner.world.model
    vel=[m.joint(name).dofadr[0] for name in geom.NAMES]
    order=[list(old['axis_names']).index(n) for n in geom.NAMES]
    advance=mj.mj_step
    taps=[]
    def grab(m,d):
        taps.append(d.qfrc_actuator[vel].copy())
        advance(m,d)
    with patch.object(mj,'mj_step',grab):
        for _ in old['board']:runner.step(None)
    np.testing.assert_array_equal(runner.targets,old['sim_mit'])
    center=k['center']
    t=k['t'][center]
    ij=z['t'].searchsorted(t)
    np.testing.assert_array_equal(z['t'][ij],t)
    ticks=(t-old['board'][0])//500000
    np.testing.assert_array_equal(ticks*500000+old['board'][0],t)
    sm=old['tick_ns'].searchsorted(t,'right')-1
    qi=z['imu_t'].searchsorted(k['imu_t'][center])
    im=z['imu'][qi]
    readings=dict(q=z['q'][ij],v=z['dq'][ij],effort=np.asarray(taps)[ticks],mit=old['sim_mit'][sm][:,order],
                  attitude=im[:,[9,6,7,8]],omega=im[:,3:6])
    p=geom.geometry(m,readings)
    np.testing.assert_allclose(p['gap'],k['gap'][center],atol=1e-12,rtol=0)
    masks={'near':p['gap']<=.010,'high':classify(p['gap'],p['balance'],p['command'])==1}
    rows=[]
    pack=dict(t=t,imu_t=k['imu_t'][center],effort=readings['effort'],mit_index=sm,**p)
    actual=k['force'][center]>=35.
    truth=np.linalg.norm(k['slip'][center],axis=2)
    for key,mask in masks.items():
        low=pair_bounds(k['kin'][center],k['allowance'][center],mask)
        pack[key+'_lower']=low
        rows.append(dict(group=group,rule=key,**compare(mask,actual,low,truth)))
    with (out/(str(group)+'_support.npz')).open('xb') as f:np.savez_compressed(f,**pack)
    print(rows,flush=True)
    return rows


def aggregate(rows):
    for group in ('C','D1','D2'):
        for n in (16,100):
            for method in ('zero','leak','z'):
                part=[v for v in rows if v['source'].startswith(group) and v['method']==method and v['steps']==n]
                rec=dict(group=group,steps=n,method=method,windows=sum(v['windows'] for v in part))
                for key in ['wheel','leg','gyro','yaw','tilt','high']:
                    rec[key]=np.average([v[key]**2 for v in part],weights=[v[key+'_n'] for v in part])**.5
                yield rec


def run(raw,prior,old,sim,obs,lab,out):
    out.mkdir()
    item=json.loads((old/'短程对照/plan.json').read_text())
    require(item['spec']['zero_fit1'][0]==json.loads((lab/'plan.json').read_text())['wheel'],'old config')
    with ProcessPoolExecutor(max_workers=4) as pool:
        paired=[pool.submit(support,(i,raw,prior,sim,obs,out)) for i in (1,2)]
        jobs=[(old/'转向输入',old/'短程对照',lab,out,n) for n in item['groups']]
        rows=[r for vals in pool.map(check,jobs) for r in vals]
        notes=[r for p in paired for r in p.result()]
    b.csv_out(out/'等间隔.csv',rows)
    b.csv_out(out/'等间隔汇总.csv',list(aggregate(rows)))
    b.csv_out(out/'仿真支撑.csv',notes)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
