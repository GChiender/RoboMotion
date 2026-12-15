"""Exact five-factor decomposition of replay loss. Never an input to the simulated plant."""
import math, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import brake_score
from .brake_sim import NEED,RMS,TOL,BASE,q,b,e

FEATURES=('gyro','down','position','speed','wheels')
MASK=np.repeat([1,2,4,16,8,16],[3,3,12,4,12,4])

def shapley(v):
    NEED(len(v)==32 and np.isfinite(v).all(),'mask coverage')
    result=[]
    for i in range(5):
        bit=1<<i
        result.append(sum((v[m]-v[m+bit])/(5*math.comb(4,m.bit_count()))for m in range(32)if not m&bit))
    NEED(np.allclose(sum(result),v[0]-v[-1],atol=1.e-13,rtol=1.e-10),'closure')
    return np.asarray(result)

def replace(a,b,m):
    NEED(a.shape==b.shape==(10,38) and 0<=m<32,'shape')
    return np.where((MASK&m)>0,b,a)

def apply(speed,x):
    driver=b.Feed(b.prior.Driver('zero'),'limited')
    return np.array([driver.action(False,z[:3],z[3:6],z[6:22],z[22:],u) for z,u in zip(x,speed,strict=True)])

def observed(r,j,order,pair):
    ix=q.ids(r,j)
    t=r['target_board_ns'][ix]
    I=r['imu_board_ns'].searchsorted(t)-1-pair[0]
    J=r['state_board_ns'].searchsorted(t)-1-pair[1]
    im=r['imu'][I]
    down=np.array([b.gravity(v[[9,6,7,8]]/np.linalg.norm(v[6:10])) for v in im])
    st=r['state'][J][:,order]
    return np.c_[im[:,3:6],down,st[:,:,0],st[:,:,1]],r['target'][ix][:,order,:6]

def task(job):
    k,meas,ref,inp,speed,cmd,mode=job
    scores=[];parts=[]
    NEED(np.array_equal(meas[0],inp[0]),'first sample divergence')
    pred=np.stack([apply(speed,replace(inp,meas,i)) for i in range(32)])
    np.testing.assert_array_equal(cmd,pred[0])
    errors=pred-ref
    matches=(abs(errors)<=TOL).all((2,3))
    NEED(matches[-1].all(),'conditional mismatch')
    for segment,sl in [('second',slice(1,2)),('early',slice(1,4)),('late',slice(4,10)),('later',slice(1,10))]:
        base=dict(case=k,mode=mode,band=segment)
        loss=np.mean(errors[:,sl,:12,0]**2,axis=(1,2))
        ff=np.mean(errors[:,sl,12:,2]**2,axis=(1,2))
        for i in range(32):
            scores.append(dict(**base,mask=i,n=len(errors[i,sl]),hits=matches[i,sl].sum(),
                leg=np.sqrt(loss[i]),ff=np.sqrt(ff[i])))
        for name,v in [('leg',loss),('ff',ff)]:
            effect=shapley(v)
            parts.append(dict(**base,metric=name,total=v[0]-v[-1],**dict(zip(FEATURES,effect))))
    return scores,parts

def run(main,old,out,label):
    selected=brake_score.frozen(out)[0]
    folder=out/label
    cases=q.TRAIN if label=='dev' else q.REVIEW
    jobs=[]
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        with np.load(folder/(k+'.npz')) as z:
            meas,ref=observed(r,j,order,z['skip'])
            for mode in dict.fromkeys([BASE,selected]):
                jobs.append((k,meas,ref,z[mode+'_inputs'],z['profile'],z[mode+'_commands'],mode))
    with ProcessPoolExecutor(4)as pool:records=list(pool.map(task,jobs))
    scores=[r for s,_ in records for r in s]
    effect=[r for _,s in records for r in s]
    e.table(folder/'观测组合.csv',scores)
    e.table(folder/'贡献.csv',effect)
    for mode in dict.fromkeys([BASE,selected]):
        for band in ('second','early','late','later'):
            rows=[r for r in effect if r['mode']==mode and r['band']==band and r['metric']=='leg']
            denom=sum(r['total'] for r in rows)
            print(label,mode,band,*[round(100*sum(r[f]for r in rows)/denom,2)for f in FEATURES])
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),sys.argv[4])
