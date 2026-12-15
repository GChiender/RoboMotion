"""Diagnose which past sensor readings best reproduce the original actions on the board clock."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from itertools import groupby
import sys
import numpy as np
from s2r_contact import policy_forecast as pf,policy_clock as pc,policy
from .assess import p,source,engine,MS,require,load,csv_out,sha,write
from .timing import observed

GRID=tuple(range(100,2001,50))


def last(t,q,g):
    require(g in (0,*GRID) and np.all(np.diff(t)>0),'clock')
    i=t.searchsorted(q-g*1000)-1
    require(min(i)>=0 and max(q-t[i])<=12*MS,'insufficient past')
    return i


def select(results):
    require(set(results)==set(p.TRAIN) and all(set(k)==set(GRID) for k in results.values()),'dev only')
    def key(g):
        v=[results[n][g] for n in p.TRAIN]
        return min(v),float(np.mean(v))
    peak=max(map(key,GRID))
    runs=[list(values) for valid,values in groupby(GRID,key=lambda g:key(g)==peak) if valid]
    def mid(seq):return min(seq,key=lambda g:(abs(g*2-seq[0]-seq[-1]),abs(g-500)))
    best=max(runs,key=lambda k:(len(k),-abs(mid(k)-500)))
    return dict(choice=mid(best),ties=runs,worst=peak[0],mean=peak[1])


def feed(raw,b):
    u=raw['target_board_ns']
    y=raw['target']
    ix=np.flatnonzero(np.diff(y[:,:,:2],axis=0).any(axis=(1,2)))+1
    ids=ix[(u[ix]>=b['board'][0])&(u[ix]<b['board'][-1])]
    order=b['order'].argsort()
    truth=y[ids][:,order,:6]
    walk=truth[:,12,4]==3.
    span=np.arange(ids[0]-300*5,ids[-1]+1,5)
    require(span[0]>=0 and np.isin(np.diff(ids),[5,10]).all() and not walk[0],'history')
    with patch.object(pc,'WORK',engine.SCRATCH):
        filtered=pf.shape(raw,u[span],1450,'sync')[(ids-span[0])//5]
    require(np.array_equal((filtered**2).sum(1)>policy.prior.CFG['cutoff_value'],walk),'mode reconstructed')
    return u[ids],order,walk,filtered,y[ids-1][:,order,:6],truth


def choose(raw,t,k,g):
    skip=g==-1 and k=='imu'
    return last(raw[k+'_board_ns'],t,max(g,0))-int(skip)


def make_input(raw,t,order,prev,g):
    j,i=(choose(raw,t,k,g) for k in ('state','imu'))
    require(min(i)>=0,'history')
    x=raw['state'][j][:,order]
    im=raw['imu'][i]
    q=im[:,6:10]
    a,b,c,d=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    down=-np.stack([2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)],axis=-1)
    return pf.Inputs(im[:,3:6],down,x[:,:,0],x[:,:,1],prev),j,i


def one(job):
    inputs,n,guards,out=job
    raw,b=source(inputs,n)
    t,order,walk,filtered,prev,actual=feed(raw,b)
    records=[];members={}
    for g in guards:
        values,j,i=make_input(raw,t,order,prev,g)
        ident=j.tobytes()+i.tobytes()
        if ident not in members:
            pred=pf.predict(values,walk,filtered,np.ones(len(t),bool))
            members[ident]=pred
        pred=members[ident]
        e=pred-actual
        dx=(t-raw['state_board_ns'][j])/MS
        di=(t-raw['imu_board_ns'][i])/MS
        rec=policy.score(e[walk])
        records.append(dict(source=n,guard=g,ratio=rec['active_hits']/rec['n'],state_ms=np.median(dx[walk]),
                   imu_ms=np.median(di[walk]),**rec))
        if out:
            with (out/f'{n}_{g}.npz').open('xb') as f:
                np.savez_compressed(f,board=t,walking=walk,reference=actual,predicted=pred,shaped=filtered,
                      state_index=j,imu_index=i,match=policy.matches(e),state_age=dx,imu_age=di)
    return records


def sensor_ticks(raw,board_start,guard):
    # Only timestamps preceding the rollout origin. No later samples or fitted ages from the evaluation span.
    q=observed(raw,board_start)[-10:]
    require(len(q)==10,'sensor history')
    out=[]
    for k in ('state','imu'):
        t=raw[k+'_board_ns']
        series=t[:t.searchsorted(board_start)]
        age=q-series[last(series,q,guard)]
        v=int(np.rint(np.median(age)/500000))
        require(0<v<20,'sensor phases')
        out.append(v)
    return tuple(out)


def run(inputs,folder):
    out=folder/'取帧'
    out.mkdir()
    design={'grid':GRID,'train':p.TRAIN,'review':p.TEST,'plan':sha(engine.SCRATCH/'sensors.md'),
            'source':sha(Path(__file__))}
    write(out/'plan.json',design)
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[r for rows in pool.map(one,[(inputs,n,GRID,None) for n in p.TRAIN]) for r in rows]
    csv_out(out/'搜索.csv',records)
    winner=select({n:{r['guard']:r['ratio'] for r in records if r['source']==n}for n in p.TRAIN})
    write(out/'frozen.json',dict(winner,grid=sha(out/'搜索.csv'),plan=sha(out/'plan.json')))
    print(winner,flush=True)
    g=load(out/'frozen.json')['choice']
    with ProcessPoolExecutor(max_workers=6) as pool:
        records=[r for rows in pool.map(one,[(inputs,n,sorted({-1,0,g,500,1450}),out)for n in p.TRAIN+p.TEST])for r in rows]
    csv_out(out/'逐段.csv',records)
    for r in records:
        if r['guard'] in (-1,g):print(*(r[k] for k in ('source','guard','active_hits','n','wheel','leg')))


if __name__=='__main__':
    *source_paths,root=map(Path,sys.argv[1:])
    run(tuple(source_paths),root)
