"""Offline ablation of unmeasured initial base translation. No subsequent state observation."""
from pathlib import Path
import numpy as np
import json,sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import mujoco as mj
from . import body as b
from .selection import c,require,sha,write,W,LEGS
from .stratify import slices,csv_out


def strict(a,b):
    return np.max(np.abs(np.r_[a,b]))<85.


def solve(a,v,h,mode):
    use=h<=min(h)+.01
    if mode=='all':return b.velocity(v,h)
    w=-v[use,2].mean()
    if mode=='up':return np.array([0.,0.,w])
    require(mode in ('roll','both'),'mode')
    t=a[use,:2]
    t=t/np.linalg.norm(t,axis=1,keepdims=True)
    xy=-np.linalg.lstsq(t,np.sum(t*v[use,:2],axis=1),rcond=.15)[0]
    return np.r_[xy,w if mode=='both' else 0.]


def infer(m,d,mode):
    mj.mj_comPos(m,d)
    a=[];v=[];h=[]
    jac=np.empty((3,m.nv))
    for i in c.ids(m):
        axis=d.geom_xmat[i,[2,5,8]]
        n=np.array([0.,0.,1.])
        radial=n-axis*axis[2]
        point=d.geom_xpos[i]-c.RADIUS*radial/np.linalg.norm(radial)
        mj.mj_jac(m,d,jac,None,point,m.geom_bodyid[i])
        a.append(np.cross(axis,n))
        h.append(point[2]-abs(axis[2])*c.HALF)
        v.append(jac@d.qvel)
    return solve(np.array(a),np.array(v),np.array(h),mode)


def job(args):
    name,src,prior,out,wheel=args
    m,par=b.model(wheel,'sr9')
    x=b.load(src,name)
    starts=slices(x['label'])
    with np.load(prior/(name+'_wheel.npz')) as f:
        np.testing.assert_array_equal(starts,f['segments'])
        old=f['records']
    rows=[]
    logs=[]
    for j,(k,load,i) in enumerate(starts):
        valid=load==-1 and strict(x['balance'][i:i+17,k],x['command'][i:i+17,k])
        trial=[]
        for mode in ('zero','roll','up','both','all'):
            with patch.object(b,'estimate',lambda m,d:infer(m,d,mode)):
                tr=b.segment(m,par,x,i,16,mode!='zero',False)
            e=tr['q_or_v_error'][:,W[k]]
            if mode=='zero':np.testing.assert_array_equal(old[j,0],e)
            rows.append(dict(source=name,wheel=LEGS[k],begin=int(x['t'][i]),label=load,absolute_gate=int(valid),mode=mode,
              mse=float(np.mean(e**2)),total_wheel_mse=float(np.mean(tr['q_or_v_error'][:,W]**2)),
              body_gyro_mse=float(np.mean(tr['gyro_error']**2)),velocity_norm=float(np.linalg.norm(tr['initial_xyz_rate']))))
            trial.append(np.r_[tr['initial_xyz_rate'][0],e])
        logs.append(trial)
    with (out/(name+'.npz')).open('xb') as f:np.savez_compressed(f,logs=logs,starts=starts)
    return rows


def run(src,prior,fit,out):
    out.mkdir()
    w=json.loads(fit.read_text())['wheel']
    names=list(json.loads((src/'inputs.json').read_text())['data'])
    write(out/'plan.json',dict(script=sha(Path(__file__)),prior=sha(prior/'files.json'),wheel=w,
        fields=['vx','vy','vz','16 speed errors'],modes=['zero','roll','up','both','all'],rank_cut=.15))
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows=[v for seq in pool.map(job,[(name,src,prior,out,w) for name in names]) for v in seq]
    csv_out(out/'逐窗.csv',rows)
    scores=[]
    for group in ['D1','D2','C']:
        for load in ('low','strict','high'):
            for mode in ('zero','roll','up','both','all'):
                sub=[r for r in rows if r['source'].startswith(group) and r['mode']==mode and
                     (r['absolute_gate'] if load=='strict' else r['label']==(-1 if load=='low' else 1))]
                if not sub:continue
                score={n:float(np.mean([x[k] for x in sub])**.5) for n,k in
                     [('rmse','mse'),('all_wheels','total_wheel_mse'),('gyro','body_gyro_mse')]}
                scores.append(dict(group=group,load=load,mode=mode,n=len(sub),**score))
                print(group,load,mode,len(sub),*[round(v,4) for v in score.values()])
    csv_out(out/'初速对比.csv',scores)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
