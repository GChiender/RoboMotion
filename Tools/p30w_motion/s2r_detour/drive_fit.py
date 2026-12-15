"""Historical nominal wheel torque proxy. No connection to hardware."""
from pathlib import Path
import sys
import numpy as np

MS=1_000_000
TICK=500_000
NAMES=('FL','FR','RL','RR')
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_detour/drive/plan.md'

def require(ok,why):
    if not ok:raise ValueError(why)

def previous(t,query):
    require(len(t)>1 and np.all(np.diff(t)>0),'order')
    i=t.searchsorted(query,'right')-1
    require(np.min(i)>=0 and (query-t[i]).max()<=4*MS,'gap')
    return i

def delayed(t,queries,lag):
    return previous(t,queries[:,None]-lag[None,:]*TICK)

def response(x,u,gain,tau,ms):
    a=np.exp(-ms/tau) if tau else 0.
    return x*a+(1.-a)*gain*u

def samples(rows):
    data=[]
    for t,u,y in rows:
        dt=np.diff(t)/MS
        require(u.shape==y.shape and len(t)==len(u)>2 and np.all((dt>0)&(dt<=4.))
                and np.isfinite(u).all() and np.isfinite(y).all(),'samples')
        data.append((dt[:,None],u[1:],y[:-1],y[1:]))
    return tuple(np.concatenate(a) for a in zip(*data))

def evaluate(rows,gain,tau_ms):
    ms,u,x,y=samples(rows)
    a=0. if not tau_ms else np.exp(-ms/tau_ms)
    prediction=response(x,u,gain,tau_ms,ms)
    return dict(n=y.size,gain=gain,tau_ms=tau_ms,rmse=float(np.mean((prediction-y)**2)**.5),
                direct=float(np.mean((y-u)**2)**.5),persistence=float(np.mean((x-y)**2)**.5),
                input_rms=float(np.mean(u**2)**.5),feedback_rms=float(np.mean(y**2)**.5),
                pole_mean=float(np.mean(a)))

def grid(rows):
    ms,u,x,y=samples(rows)
    for tau in np.arange(21)*.5:
        a=0. if not tau else np.exp(-ms/tau)
        b=(1-a)*u
        require(np.sum(b*b)>1e-10,'zero input')
        gain=max(0.,float(np.sum((y-a*x)*b)/np.sum(b*b)))
        yield evaluate(rows,gain,float(tau))

def fit(rows):
    return min(grid(rows),key=lambda rec:rec['rmse'])

def series(r,order,lag,at,left,right):
    from s2r_visibility.brake_clock import report
    t=r['state_board_ns']
    keep=(t>=at+left*MS)&(t<at+right*MS)
    ts=t[keep];x=r['state'][keep][:,order]
    require(len(ts)>1 and ts[0]<at+(left+4)*MS and ts[-1]>=at+(right-4)*MS and
            np.all(x[:,:,5]==4096) and np.all(x[:,:,6]==0),'health')
    indices=delayed(r['target_board_ns'],ts,lag)
    commands=r['target'][indices,order]
    return ts-at,2*report(commands,x)[:,-4:],2*x[:,-4:,2]

def versions():
    from s2r_blind.rear_geo import e,p,s,q,flt,b
    from s2r_watch import fit_roll
    from s2r_impact import axle_core
    src=[Path(m.__file__) for m in (p,p.y.f,s,s.c,q,flt,b,fit_roll,axle_core)]
    return {f.name:e.sha(f) for f in [PLAN,*src,*sorted(Path(__file__).parent.glob('drive_*.py'))]}

def calibrate(main,old,out):
    from s2r_blind.rear_geo import q,e,s
    out.mkdir(exist_ok=False)
    cases={};sources={}
    for k,r,j,order,path in q.events(main,old):
        if k not in q.TRAIN:continue
        at=r['target_board_ns'][j]
        prefix=s.history.cut(r,at)
        lag=s.prefix(prefix,at,order)[0]
        cases[k]=series(prefix,order,lag,at,-1000,0)
        sources[k]=dict(ns=int(at),sha=e.sha(path),lag=lag.tolist())
        if len(cases)==len(q.TRAIN):break
    require(tuple(cases)==q.TRAIN,'development only')
    allrows=list(cases.values())
    choices=list(grid(allrows))
    chosen=min(choices,key=lambda r:r['rmse'])
    e.table(out/'响应搜索.csv',choices)
    checks=[dict(scope='all',**chosen)]
    for k in cases:
        checks.append(dict(scope='omit_'+k,**fit([v for key,v in cases.items() if key!=k])))
    for i,name in enumerate(NAMES):
        checks.append(dict(scope=name,**fit([(t,u[:,i:i+1],y[:,i:i+1]) for t,u,y in allrows])))
    e.table(out/'敏感性.csv',checks)
    e.write(out/'响应冻结.json',dict(sources=sources,selection=chosen,versions=versions(),
        sensitivity=e.sha(out/'敏感性.csv'),grid=e.sha(out/'响应搜索.csv')))
    print(chosen)

if __name__=='__main__':calibrate(*map(Path,sys.argv[1:]))
