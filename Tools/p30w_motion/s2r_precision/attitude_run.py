"""Physical check of a tilted floor in floor coordinates. Never modify old packages."""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .attitude_observe import c,frozen
from .attitude import rotate,floor_gravity

NAMES=['fit1','mount','mean','body','full','floor']
ORIGINAL=c.predict
mj=c.mj

def transform(imu,S):
    """Premultiply Q_world_sensor by Q_floor_world."""
    f=np.empty(4)
    mj.mju_mat2Quat(f,S.T.ravel())
    x=imu.copy().astype(float)
    q=np.empty(4)
    mj.mju_mulQuat(q,f,x[[9,6,7,8]])
    x[[9,6,7,8]]=q/np.linalg.norm(q)
    return x

def projected(reset,req,board,obs,clock,i,name,R,par,group):
    if name in ('fit1','mount'):
        return ORIGINAL(reset,req,board,obs,clock,i,name,R)
    z=par['full']
    body=rotate(par['mean'] if name=='mean' else [0,0] if name=='floor' else z[:2])
    if name in ('body','mean'):
        return ORIGINAL(reset,req,board,obs,clock,i,'mount',body)
    S=rotate(z[2:4] if group=='C' else z[4:])
    v=S.T@np.array([0.,0.,-1.])
    aligned=dict(obs,imu=transform(obs['imu'],S))
    if reset.last is None:
        model,_,_=c.base.initialize(reset,req,board,aligned,clock,i,c.base.config('fit1',0.))
        w=model.world
        g=w.model.opt.gravity
        c.require(np.all(g[:2]==0) and g[2]<0,'gravity')
        g[:]=np.linalg.norm(g)*v
        w.gravity=lambda:floor_gravity(model.data.qpos[3:7],v)
    result=ORIGINAL(reset,req,board,aligned,clock,i,'mount',body)
    q=result[0][0,3:7]
    original=obs['imu'][[9,6,7,8]].astype(float)
    np.testing.assert_allclose(body.T@floor_gravity(q,v),
          floor_gravity(original/np.linalg.norm(original),[0,0,-1]),rtol=0,atol=1e-10)
    return result

def trial(job):
    tasks,par=job
    def pred(*a):return projected(*a,par,tasks[3][0])
    with patch.object(c,'predict',pred),patch.object(c,'NAMES',NAMES):
        row=c.trial(tasks)
    idx={}
    for key,folder in [('prior',tasks[1]),('new',tasks[2])]:
        with np.load(folder/row['file'])as f:idx[key]=dict(f)
    prior,b=idx['prior'],idx['new']
    for key in ('start','cutoff','truth','gyro'):
        np.testing.assert_array_equal(prior[key],b[key])
    for name in NAMES[:2]:
        k=list(prior['models']).index(name)
        for key in ('sim','mit','normal'):
            np.testing.assert_array_equal(prior[key][:,k],b[key][:,NAMES.index(name)])
    return row

def run(inputs,old,out,stage):
    lock=frozen(inputs,old,out)
    tag={'train':'开发','review':'复验'}[stage]
    dest=out/tag
    R=c.body.load(inputs[0],'D1L')['R']
    jobs=[((inputs,old/tag,dest,n,j,R),lock['estimate']) for n in
            (c.TRAIN if stage=='train' else c.TEST) for j in range(1+int(n.startswith('D')))]
    with c.ProcessPoolExecutor(max_workers=4)as pool:rows=list(pool.map(trial,jobs))
    c.require(sum(r['n']for r in rows)==(169 if stage=='train' else 161),'coverage')
    c.csv_out(dest/'轨迹.csv',rows)
    with patch.object(c,'NAMES',NAMES):c.select(dest)

if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,files)),Path(old),Path(out),stage)
