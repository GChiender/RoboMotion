"""Command-conditioned diagnostic, never a replacement plant. No feedback at inference."""
from pathlib import Path
import sys
import numpy as np
from s2r.assess import table
from s2r.identify import group, write, SHA
from .run_cycle import sha
from s2r import clock

LAGS = (4,6,8,10,14,18,22,26,30,36,44,54,66,80,100,120,140,160,180,200)
WHEEL = np.arange(16)%4 == 3
LIMIT = np.where(WHEEL,.15,.02)


def taps(t,x,query,lags):
    lag = np.asarray(lags)
    if (len(t)!=len(x) or x.shape[1:]!=(16,) or not len(query) or not len(lag)
            or lag.min()<1 or np.any(np.diff(lag)<=0) or np.any(np.diff(query)<=0)
            or np.any(np.diff(t)<=0)):
        raise ValueError('invalid axis list or clock')
    request = query[:,None]-lag*1_000_000
    i = t.searchsorted(request,side='right')-1
    if i.min()<0 or np.any(request-t[i]>4_000_000):
        raise ValueError('incomplete history')
    clock(t[i.min():i.max()+1],4)
    values = x[i]
    if not np.isfinite(values).all():
        raise ValueError('invalid motor command')
    return values


def fit(x,y,penalty,coupled):
    """Ridge with the input normalizer learned on calibration samples only."""
    x=x.reshape(len(x),-1)
    center=x.mean(0)
    scale=x.std(0).clip(1e-6)
    offset=y.mean(0)
    z=(x-center)/scale
    beta=np.zeros((x.shape[1],16))
    if penalty<=0 or not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError('invalid regression data')
    if coupled:
        beta=np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]), z.T@(y-offset))
    else:
        for i in range(16):
            features=z[:,i::16]
            beta[i::16,i]=np.linalg.solve(features.T@features+penalty*np.eye(features.shape[1]),
                                            features.T@(y-offset)[:,i])
    return dict(center=center,scale=scale,offset=offset,beta=beta)


def pred(co,x):
    return ((x.reshape(len(x),-1)-co['center'])/co['scale'])@co['beta']+co['offset']


def select(x):
    return x[:,np.arange(16),WHEEL.astype(int)]


def signals(raw,split):
    seq=group(raw,split)
    board=seq['board']
    t=raw['state_board_ns']
    idx=(t>=board[0])&(t<=board[-1])
    ts=t[idx]
    clock(ts,4)
    x=taps(raw['target_board_ns'],select(raw['target']),ts,LAGS)
    y=select(raw['state'][idx])
    return ts,x,y,seq['edges']


def metrics(yhat,y):
    e=yhat-y
    rms=(np.mean(e**2,axis=0))**.5
    return dict(samples=len(e),rmse=rms.tolist(),max_leg=float(rms[~WHEEL].max()),
        max_wheel=float(rms[WHEEL].max()),passed=int((rms<=LIMIT).sum()),
        p95=np.quantile(abs(e),.95,axis=0).tolist(),peak=np.max(abs(e),axis=0).tolist())


def run(path,out):
    if sha(path)!=SHA:
        raise ValueError('unregistered data')
    out.mkdir(parents=True)
    raw=dict(np.load(path,allow_pickle=False))
    names=raw['joint_names']
    np.testing.assert_array_equal([a.endswith('_foot_joint') for a in names],WHEEL)
    t,x,y,edges=signals(raw,0)
    # Fixed penalty, same in both comparisons. No tuning on the second pair.
    for key in ['own','all']:
        with (out/(key+'.npz')).open('xb') as f:
            np.savez_compressed(f,**fit(x,y,10.,key=='all'))
    frozen=out/'frozen.json'
    write(frozen,dict(input_sha256=SHA,script_sha256=sha(Path(__file__)),
        first_ns=t[[0,-1]].tolist(),axes=names.tolist(),lags_ms=LAGS,penalty=10.,
        models={k:sha(out/(k+'.npz')) for k in ['own','all']}))
    times,features,response,hold=signals(raw,1)
    if times[0]-max(LAGS)*1_000_000<=t[-1]:
        raise ValueError('overlapping history')
    data=dict(frozen_sha256=sha(frozen),independent=False)
    axes=[]
    for label,ts,xx,yy,events in [('first',t,x,y,edges),('second',times,features,response,hold)]:
        arrays=dict(board_ns=ts,measured=yy,command_lag4=xx[:,0])
        result={}
        for key in ('own','all'):
            co=dict(np.load(out/(key+'.npz')))
            arrays[key]=yp=pred(co,xx)
            result[key]={'complete':metrics(yp,yy)}
            for side,(a,b) in zip(('left','right'),events):
                ix=(ts>=a+1_000_000_000)&(ts<b-1_000_000_000)
                result[key][side]=metrics(yp[ix],yy[ix])
            print(label,key,*(result[key]['complete'][k] for k in ('samples','passed','max_leg','max_wheel')))
        data[label]=result
        with (out/(label+'.npz')).open('xb') as f:
            np.savez_compressed(f,**arrays)
        for i,name in enumerate(names):
            a,b=(result[k]['complete'] for k in ('own','all'))
            axes.append((label,name,'rad/s' if WHEEL[i] else 'rad',a['rmse'][i],b['rmse'][i],
                        b['p95'][i],b['peak'][i],LIMIT[i],b['rmse'][i]<=LIMIT[i]))
    table(out,'逐轴预测.csv',['组','轴','单位','单轴RMSE','联轴RMSE','联轴绝对差P95','联轴峰差','筛查线','联轴通过'],axes)
    write(out/'scores.json',data)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
