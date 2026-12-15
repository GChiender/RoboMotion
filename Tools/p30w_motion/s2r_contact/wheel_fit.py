"""Predefined search on D1. D2 is historical same-day evidence, not a blind session."""
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
from .selection import samples,bundle,rollout,collect,require,MS,I,LEGS,write,sha
from s2r_recheck.rotate import csv_out

GRID=[[.5,1.],[0.,.005,.012,.025,.05,.09],[0.,.05,.15,.35,.7,1.],[0.,.15,.45,1.,1.5]]
DELAYS=list(range(0,11))
COL=['gain','armature','damping','dry','delay_ms']


def error(delta,items):
    # Equal weight to each wheel even if an interval yields much more evidence for one axle.
    return np.sqrt(np.mean([np.mean(delta[:,:,items[:,1]==k]**2,axis=(1,2)) for k in np.unique(items[:,1])],axis=0))


def train(streams):
    require(set(streams)=={0,1},'only first pair allowed')
    items=samples(streams,15.)
    require(set(items[:,1])==set(range(4)),'missing wheel')
    trials=[]
    def evaluate(p,d):
        z=bundle(streams,items,d)
        pred=rollout(z,p)
        score=error(pred-z['v'][1:],items)
        for a,v in zip(p,score):trials.append((float(v),tuple(map(float,(*a,d)))))
    for d in DELAYS:evaluate(list(product(*GRID)),d)
    # Local refinement around the best coarse point for each of two externally specified scales.
    for g in GRID[0]:
        _,(_,a,b,f,t)=min(x for x in trials if x[1][0]==g)
        def near(x,step):return sorted({round(max(0.,x+i*step),5) for i in (-1,0,1)})
        p=list(product([g],near(a,max(.002,a*.25)),near(b,max(.025,b*.33)),near(f,max(.075,f*.33))))
        for h in [-.5,0,.5]:
            if 0<=t+h<=10:evaluate(p,t+h)
    return sorted(set(trials))


def held(z,p,leg):
    out=rollout(z,p[:4],leg)[0]
    return out-z['v'][1:]


def evaluate(streams,params,gap,extra,aligned,save=None):
    items=samples(streams,gap,extra)
    out=[];data=dict(items=items)
    for name,p in params.items():
        z=bundle(streams,items,p[4])
        e=held(z,p,True)
        no=held(z,p,False)
        if save is not None:
            data.update(t=z['t'],ref=z['v'],carrier=z['link'],gap=z['gap'],balance=z['balance'],command=z['command'])
            data[name]=e+z['v'][1:]
            data[name+'_isolated']=no+z['v'][1:]
            for key in ('u','next','ns'):data[name+'_'+key]=z[key]
        for seg in [-1,*streams.keys()]:
            for k in [-1,*range(4)]:
                mask=((items[:,0]==seg)|(seg==-1))&((items[:,1]==k)|(k==-1))
                def rmse(x):return float(np.sqrt(np.mean(x[:,mask]**2))) if mask.any() else None
                out.append(dict(segment=seg,leg='all' if k==-1 else LEGS[k],gap_mm=gap,force_gate=extra,corrected=aligned,
                   config=name,windows=int(mask.sum()),rmse=rmse(e),isolated=rmse(no),persistence=rmse(z['v'][1:]-z['v'][0]),
                   last=rmse(e[-1:]),equal_leg=float(error(e[None,:,mask],items[mask])[0]) if mask.any() else None))
    if save:
        with save.open('xb') as f:np.savez_compressed(f,**data)
    return out


def run(raw,meta,out):
    out.mkdir()
    write(out/'design.json',dict(source=sha(raw),reference=sha(meta),inputs=[sha(Path(__file__).with_name(f+'.py')) for f in
          ['spin','selection','wheel_fit']],grid=GRID,keys=COL,delay=DELAYS,window_intervals=16,trim_each=2,
          criteria=[15.,85.],equal_weight='wheel',split=[[0,1],[2,3]],inertia=I))
    def source(group,correction=True):
        return dict((i,collect(raw,meta,i,correction)) for i in (group*2,group*2+1))
    def subset(x):return {k:p[0] for k,p in x.items()}
    a=source(0)
    trials=train(subset(a))
    csv_out(out/'拟合扫描.csv',[dict(loss=x,**dict(zip(COL,p))) for x,p in trials])
    candidates={'stock':[1.,0.,1.,0.,0.],'reported':[.5,0.,1.,0.,5.],'sit':[1.,0.,1.,3.,0.]}
    for i,g in enumerate(GRID[0]):
        candidates['fit'+str(i)]=list(min(v for v in trials if v[1][0]==g)[1])
    write(out/'frozen.json',dict(keys=COL,models=candidates,lowest=list(trials[0][1]),n=len(trials)))
    frozen=json.loads((out/'frozen.json').read_text())
    print(frozen,flush=True)
    b=source(1)
    write(out/'continuity.json',{i:r[1] for i,r in {**a,**b}.items()})
    result=[]
    for group,src in enumerate([a,b]):
        rows=evaluate(subset(src),frozen['models'],15.,True,True,out/('g'+str(group+1)+'.npz'))
        for r in rows:
            if r['leg']=='all' and r['segment']==-1:print(group+1,r,flush=True)
        for gap,extra in [(10.,True),(18.,True),(25.,True),(15.,False)]:
            rows+=evaluate(subset(src),frozen['models'],gap,extra,True)
        rows+=evaluate(subset(source(group,False)),frozen['models'],15.,True,False)
        result.extend(dict(group=group+1,**row) for row in rows)
    csv_out(out/'空载窗口.csv',result)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
