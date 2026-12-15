"""Re-check MIT conditioning using two training speeds. No ground-truth state at inference."""
import sys
import json
from pathlib import Path
import numpy as np
from . import forward as f
from .transfer import META, URDF, checked, validate
from .run_cycle import sha

TRAIN={
    '原地左转60度_002':'7a4cc853c796764c2b2d093a66aeecd791a1136ce8da7964610e0453538b776d',
    '原地右转60度_001':'d49590af0a16e8a912859391c4a101d39572031333b4ad201ffda8ab472b1233',
}
PAIRS=(4,26,66,140)


def expand(x):
    i,j=np.triu_indices(16)
    features=[x.reshape(len(x),-1)]
    for lag in PAIRS:
        z=x[:,f.LAGS.index(lag)]
        features.append(z[:,i]*z[:,j])
    return np.column_stack(features)


def guard(intervals):
    windows=sorted(intervals)
    if (any(a>=b for a,b in windows)
            or any(c-b<=max(f.LAGS)*1_000_000 for (_,b),(c,_) in zip(windows,windows[1:]))):
        raise ValueError('overlap including MIT history')
    return True


def extract(src,name,pin,axes):
    meta=checked(src/(name+'.json'),pin)
    r=meta['trial']
    a,b=(r['result'][k+'_imu_board_ns'] for k in ('first','last'))
    if (r['device']!='P30W-C0-HW0D3' or r['urdf_sha256']!=URDF or r['name']!=name
            or r['execution_status']!='aborted' or abs(r['schedule']['slow_yaw_rad_s'])!=.18
            or r['capture_id']!=meta['capture_id']):
        raise ValueError('unknown capture')
    w=checked(src/(name+'.npz'),meta['native_sha256'])
    validate(w,axes)
    ix=(w['send_ns']>=a)&(w['send_ns']<=b)
    t=w['send_ns'][ix]
    x=f.taps(w['raw_target_send_ns'],f.select(w['raw_target']),t,f.LAGS)
    return t,x,np.where(f.WHEEL,w['dq'][ix],w['q'][ix])


def run(path,src,dest):
    raw=checked(path,f.SHA)
    axes=raw['joint_names'].tolist()
    train={k:extract(src,k,p,axes) for k,p in TRAIN.items()}
    train['首组']=f.signals(raw,0)[:3]
    intervals=lambda rows:[(int(t[0]),int(t[-1])) for t,x,y in rows.values()]
    guard(intervals(train))
    dest.mkdir(parents=True)
    frozen=dest/'frozen.json'
    card=dict(sha256=sha(Path(__file__)),manual_sha256=f.SHA,historical_input=TRAIN,old_status='aborted',
          train_ns=intervals(train),axes=axes,lags=f.LAGS,pairwise_lags=PAIRS,penalty=10.,models={})
    xt=np.concatenate([x for t,x,y in train.values()])
    yt=np.concatenate([y for t,x,y in train.values()])
    funcs={'linear':lambda x:x,'interaction':expand}
    for key,func in funcs.items():
        model=f.fit(func(xt),yt,10.,True)
        p=dest/(key+'.npz')
        with p.open('xb') as fp:np.savez_compressed(fp,**model)
        card['models'][key]=sha(p)
    f.write(frozen,card)
    test={k:extract(src,k,p,axes) for k,p in META.items()}
    test['次组']=f.signals(raw,1)[:3]
    guard(intervals(train)+intervals(test))
    record=dict(frozen_sha256=sha(frozen),independent=False,tests=META,results={})
    rows=[]
    for case,(t,x,y) in test.items():
        result={}
        values=dict(board_ns=t,measured=y)
        for key,func in funcs.items():
            model=checked(dest/(key+'.npz'),card['models'][key])
            values[key]=f.pred(model,func(x))
            result[key]=m=f.metrics(values[key],y)
            print(case,key,m['samples'],m['passed'],m['max_leg'],m['max_wheel'])
            for i,n in enumerate(axes):
                rows.append([case,key,n,'rad/s' if f.WHEEL[i] else 'rad',m['rmse'][i],m['p95'][i],
                             m['peak'][i],f.LIMIT[i],m['rmse'][i]<=f.LIMIT[i]])
        with (dest/(case+'.npz')).open('xb') as fp:np.savez_compressed(fp,**values)
        record['results'][case]=result
    f.write(dest/'scores.json',record)
    f.table(dest,'各速度逐轴.csv',['窗','特征','轴','单位','RMSE','绝对差P95','峰差','筛查线','通过'],rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
