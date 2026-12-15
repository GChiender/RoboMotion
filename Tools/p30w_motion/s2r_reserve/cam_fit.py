"""Calibrate only on D1. The other events cannot be passed to calibration."""
from pathlib import Path
import json, sys, hashlib
from scipy.optimize import least_squares
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .cam_math import mount, ray, Integral, rolling, crossres
from .cam_source import load, require, sha, table, write, CAMS, HERE, TRAIN

LOW=np.array([280,-.48,-25,-25,-25,-40,-60.])
HIGH=np.array([560,.25,25,25,25,40,60.])
INITIAL=np.array([383.,-.12,0,0,0,11,0])
NAMES=('f','k','about_right','about_down','about_forward','delay_ms','readout_ms')
TAGS={'nominal':0,'lens':2,'rigid':5,'clock':6,'row':7}


def inputs(root,event,cam):
    g=[r for r in load(root/'三轴.csv') if r['event']==event]
    base=int(g[0]['board_ns'])
    w=np.array([[float(r[k]) for k in ('wx','wy','wz')]for r in g])
    t=np.array([(int(r['board_ns'])-base)*1e-6 for r in g])
    integ=Integral(t,w)
    rows=[r for r in load(root/'帧间.csv') if (r['event'],r['camera'])==(event,cam)]
    with np.load(root/'角点.npz',allow_pickle=False) as zz:tracks=zz[event+cam]
    begin=np.array([(int(r['begin_ns'])-base)*1e-6 for r in rows])
    end=np.array([(int(r['end_ns'])-base)*1e-6 for r in rows])
    require(np.array_equal(begin[1:],end[:-1]) and
            np.array_equal(np.bincount(tracks[:,0].astype(int)),[int(r['selected']) for r in rows]),'intervals')
    return rows,tracks,begin,end,integ


def fit(job):
    path,cam,part=job
    rows,tracks,start,stop,integ=inputs(path,'D1',cam)
    require(len(rows)==224 and {r['event'] for r in load(path/'帧间.csv')}==set(TRAIN),'fit split')
    cut=len(rows)//2
    mask=np.ones(len(tracks),dtype=bool) if part=='all' else (tracks[:,0]<cut)==(part=='first')
    # Keep one point in three in stable frame order, independent of gyro and residual.
    use=tracks[mask][::3]
    index=use[:,0].astype(int);x=use[:,1:3];y=use[:,3:]
    def loss(par):
        f,k,*angles=par[:5]
        m=mount(cam,angles)
        # Both image rows contribute, so the readout model alters duration as well as phase.
        s=start[index]+rolling(x[:,1],*par[5:])
        e=stop[index]+rolling(y[:,1],*par[5:])
        w=integ(s,e)@m.T
        return (f*crossres(ray(x,f,k),ray(y,f,k),w)).ravel()
    status=[]
    par=INITIAL.copy()
    for tag,n in TAGS.items():
        if not n:
            pred=par.copy();pred[1]=0.
            result=dict(nfev=0,rank=0,cond=0,active=0)
        else:
            def fun(theta):return loss(np.r_[theta,par[n:]])
            res=least_squares(fun,par[:n],bounds=(LOW[:n],HIGH[:n]),loss='soft_l1',f_scale=1.3,
                          ftol=1e-8,xtol=1e-8,gtol=1e-8,max_nfev=60,x_scale='jac')
            require(res.success,'solver')
            par[:n]=res.x
            scaled=res.jac*(HIGH[:n]-LOW[:n])
            result=dict(nfev=res.nfev,rank=np.linalg.matrix_rank(scaled),cond=np.linalg.cond(scaled),
                        active=int(sum(abs(res.active_mask))))
            pred=par.copy()
        z=np.linalg.norm(loss(pred).reshape((-1,3)),axis=1)
        status.append(dict(camera=cam,part=part,method=tag,n=len(index),**dict(zip(NAMES,pred)),
                    median_px=np.median(z),p95_px=np.percentile(z,95),**result))
    return status


def proof(path):
    folder=Path(__file__).parent
    files=[*(folder/f'cam_{n}.py' for n in ('math','source','fit','eval')),HERE/'plan.md',
           *(path/'开发'/n for n in ('三轴.csv','帧间.csv','角点.npz')),path/'模型.csv']
    return {p.name:sha(p) for p in files}


def locked(path):
    params=json.loads((path/'冻结.json').read_text())
    require(params['hashes']==proof(path) and params['train']==['D1'] and params['primary']=='clock','model changed')
    return {(r['camera'],r['method']):np.array([float(r[k]) for k in NAMES])
           for r in load(path/'模型.csv') if r['part']=='all'}


def calibrate(path):
    jobs=[(path/'开发',c,p)for c in CAMS for p in ('all','first','second')]
    with ThreadPoolExecutor(3) as pool:
        values=[r for rs in pool.map(fit,jobs) for r in rs]
    table(path/'模型.csv',values)
    write(path/'冻结.json',dict(train=['D1'],primary='clock',nominal=11,hashes=proof(path),
                                bounds=[LOW.tolist(),HIGH.tolist()]))
    print('D1 calibration frozen',sha(path/'冻结.json'))


if __name__=='__main__':calibrate(Path(sys.argv[1]))
