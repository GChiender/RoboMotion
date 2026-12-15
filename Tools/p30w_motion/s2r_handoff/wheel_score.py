"""Compare true state, output filtering and policy filtering with matched clocks."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from .wheel_run import read,sha,csv_out,write,require,H,STEP,MS
from .wheel import TAPS,MODELS
from s2r_dispatch.initial import block_weights
CASES=[('raw','raw',False)]+[(p,q,False)for tap in TAPS[1:] for p,q in [('raw',tap),(tap,'raw'),(tap,tap)]]+[
    ('raw','raw',True),('phase','phase',True),('avg','avg',True)]
LABELS=[f'{u}_{v}'+('_age'if a else '') for u,v,a in CASES]

def rms(q):return float(np.mean(q*q)**.5)

def predict_readout(x):
    v=x['velocity']
    n=len(v)
    lag=int(x['lag_ticks'])
    steps=x['age_hat']
    out=[]
    for actor,mode,cal in CASES:
        y=v[:,:,TAPS.index(actor)]
        ix=H[None]-steps[:,None] if cal else np.broadcast_to(H,(n,len(H)))
        def fetch(ids):
            return y[np.arange(n)[:,None,None],np.arange(len(MODELS))[None,:,None],ids[:,None,:]]
        if mode in ('raw','phase'):
            z=fetch(ix-(lag if mode=='phase' else 0))
        else:
            width=16 if mode=='wide' else 2*lag
            z=(.5*(fetch(ix)+fetch(ix-width))+sum(fetch(ix-i)for i in range(1,width)))/width if width else fetch(ix)
        out.append(z)
    return np.stack(out,axis=2)

def errors(x):
    v=predict_readout(x)
    first=x['sim'][:,:,0,1:,38:42]
    np.testing.assert_array_equal(v[:,:,0],first)
    d=v-x['truth'][:,None,None,:,12:,1]
    gyro=x['sim'][:,:,:,1:,7:10]-x['gyro'][:,None,None]
    leg=x['sim'][:,:,:,1:,10:22]-x['truth'][:,None,None,:,:12,0]
    cmd=np.stack([a[:,:,q.searchsorted(H)-1] for a,q in zip(x['commands'],x['slots'])])
    td=cmd-x['target'][:,None,None]
    return d,leg,gyro,td

def encoder(x,seg):
    valid=x['encoder_valid']
    delta=x['encoder_rate']
    n=len(valid)
    for m,model in enumerate(MODELS):
        # Feedback velocity and displacement are independent scoring targets.
        v=x['velocity'][:,m,0,:41]
        q=x['sim'][:,m,0,:2,22:26]
        avg=(q[:,1]-q[:,0])/.02
        trap=np.mean(.5*(v[:,1:]+v[:,:-1]),1)
        last=x['truth'][:,0,12:,1]
        for a,label in enumerate([*x['axes'][12:],'all']):
            sl=slice(a,a+1)if a<4 else slice(None)
            k=valid[:,sl]
            def score(y):return rms(y[:,sl][k])if k.any() else None
            yield dict(segment=seg,model=model,axis=label,windows=n,possible=k.size,valid=k.sum(),unsupported=(~k).sum(),
                observed_ms=np.diff(x['encoder_dates']).mean()/MS,dq_rmse=score(avg-delta),
                trap_rmse=score(trap-delta),v_rmse=score(v[:,-1]-last),v_minus_dq=score(last-delta))

def run(out):
    summary=[];axis=[];directions=[];contrast=[];angles=[];age=[];detail=[]
    for stage in ['开发','复验']:
        groups=defaultdict(list)
        for item in read(out/stage/'轨迹.csv'):
            seg=item['segment']
            path=out/stage/item['file']
            require(sha(path)==item['sha256'],'trace')
            with np.load(path)as f:x=dict(f)
            require((x['start'][:,None]>x['cutoff']).all(),'input cutoff')
            a=x['age']/MS
            v=x['age_hat'][:,None]*.5
            age.append(dict(segment=seg,n=len(a),actual=a.mean(),pred=v.mean(),
                mae=abs(a-v).mean(),p95=np.percentile(abs(a-v),95),worst=abs(a-v).max()))
            angles.extend(encoder(x,seg))
            d,l,g,c=errors(x)
            cols=[*x['axes'][12:]]
            groups[item['source']].append((d,l,g,c))
            for j,model in enumerate(MODELS):
                for k in [0,4,9]:
                    for z,tag in enumerate(LABELS):
                        q=TAPS.index(CASES[z][0])
                        directions.append(dict(segment=seg,ms=20*(k+1),model=model,variant=tag,windows=len(d),
                            wheel=rms(d[:,j,z,k]),command=rms(c[:,j,q,k]),leg=rms(l[:,j,q,k]),gyro=rms(g[:,j,q,k])))
                    for i,at in enumerate(x['start']):
                        detail.append(dict(segment=seg,start=at,model=model,ms=20*(k+1),age=a[i,k],pred_age=v[i,0],
                            **{tag:rms(d[i,j,z,k])for z,tag in enumerate(LABELS)}))
        for source,parts in groups.items():
            d,l,g,c=[np.concatenate(y) for y in zip(*parts)]
            weights=block_weights([len(y[0])for y in parts])/len(d)
            for j,model in enumerate(MODELS):
                for k in range(10):
                    base=dict(stage=stage,source=source,ms=20*(k+1),model=model,windows=len(d))
                    for z,tag in enumerate(LABELS):
                        q=TAPS.index(CASES[z][0])
                        err=d[:,j,z,k]
                        names=dict(**base,variant=tag)
                        rx=(np.mean(err**2,axis=0))**.5
                        summary.append(dict(**names,wheel=rms(err),passes=int(sum(rx<=.15)),leg=rms(l[:,j,q,k]),
                            gyro=rms(g[:,j,q,k]),cmd=rms(c[:,j,q,k]),gain=rms(d[:,j,0,k])-rms(err)))
                        for a,col in enumerate(cols):
                            axis.append(dict(**names,axis=col,rmse=rx[a],bias=err[:,a].mean(),passed=int(rx[a]<=.15)))
                        if k not in (0,4,9):continue
                        diff=d[:,j,0,k]**2
                        other=err**2
                        for a,col in enumerate([*cols,'all']):
                            old,new=[u[:,a] if a<4 else u.mean(1) for u in (diff,other)]
                            gains=(weights@old)**.5-(weights@new)**.5
                            low,high=np.percentile(gains,[2.5,97.5])
                            contrast.append(dict(**names,axis=col,base=old.mean()**.5,candidate=new.mean()**.5,
                                gain=old.mean()**.5-new.mean()**.5,lo=low,hi=high))
    tables=dict(分组=summary,分轴=axis,方向=directions,配对=contrast,编码增量=angles,时间相位=age,逐窗=detail)
    for key,y in tables.items():csv_out(out/(key+'.csv'),y)
    write(out/'统计.json',dict(score=sha(Path(__file__)),fields=LABELS,block=5,reps=2000,
                    counts={k:len(v)for k,v in tables.items()}))
if __name__=='__main__':run(Path(sys.argv[1]))
