"""Use stationary command history to diagnose which earlier feedback the onboard policy could have seen."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from . import sense as s,assess as a
from .timing import observed,require,MS,anchor
from s2r_initial.state import source,p
from s2r_contact.catalog import csv_out,write,load,sha
from s2r_contact import policy,policy_forecast as pf
SKIP=((0,0),(0,1),(1,0),(1,1))


def select(scores,n):
    require(len(scores)==4 and n>0 and min(scores)>=0 and max(scores)<=n,'scores')
    best=max(scores)
    return scores.index(best) if best>=max(3,.6*n) and scores.count(best)==1 else None


def past_only(raw,at):
    d={}
    for k in ('target','state','imu'):
        t=k+'_board_ns'
        j=raw[t].searchsorted(at)
        d[t]=raw[t][:j]
        d[k]=raw[k][:j]
    return d


def diagnostic(d,at,order,guard):
    q=observed(d,at)[-12:]
    ix=d['target_board_ns'].searchsorted(q)
    require(len(q)==12 and np.all(np.diff(ix)==10) and
            (d['target'][ix,3::4,4]==5).all() and max(q)<at,'requires standing')
    c=dict(t=q,order=order,previous=d['target'][ix-1][:,order,:6])
    actual=d['target'][ix][:,order,:6]
    hits=[]
    for js,gs in SKIP:
        values=pf.measured(d,c,dict(state_skip=js,imu_skip=gs))
        pred=pf.predict(values,np.zeros(len(q),bool),np.zeros((len(q),3)),np.ones(len(q),bool))
        diff=pred[5:,:12,0]-actual[5:,:12,0]
        hits.append(int(sum(np.max(abs(diff),axis=1)<=1e-6)))
    pick=select(hits,len(q)-5)
    defaults=s.sensor_ticks(d,at,guard)
    if pick is None:resolved=defaults
    else:
        v=[]
        for stream,k in zip(('state','imu'),SKIP[pick]):
            stamps=d[stream+'_board_ns']
            i=s.last(stamps,q,0)-k
            require(min(i)>=0,'past only')
            v.append(int(np.rint(np.median(q-stamps[i])/500000)))
        resolved=tuple(v)
    return hits,pick,defaults,resolved


def generate(raw,b,guard):
    t=int(b['board'][0])
    prior=past_only(raw,t)
    hits,pick,defaults,chosen=diagnostic(prior,t,b['order'].argsort(),guard)
    return dict(h00=hits[0],h01=hits[1],h10=hits[2],h11=hits[3],pick=pick,guard=guard,
                origin=t,last_imu=int(prior['imu_board_ns'][-1]),last_state=int(prior['state_board_ns'][-1]),
                last_target=int(prior['target_board_ns'][-1]),state_half=chosen[0],imu_half=chosen[1],
                default_state_half=defaults[0],default_imu_half=defaults[1])


def filename(n,mode):return n+'_'+(mode or 'conditional')+'.npz'


def score_one(job):
    inputs,n,case,folder=job
    raw,b=source(inputs,n)
    t,order,walk,filtered,prev,actual=s.feed(raw,b)
    aidx=case['pick']
    if aidx is None:
        values,j,k=s.make_input(raw,t,order,prev,case['guard'])
    else:
        js,gs=SKIP[aidx]
        values=pf.measured(raw,dict(t=t,order=order,previous=prev),dict(state_skip=js,imu_skip=gs))
        j=raw['state_board_ns'].searchsorted(t)-1-js
        k=raw['imu_board_ns'].searchsorted(t)-1-gs
    pred=pf.predict(values,walk,filtered,np.ones(len(t),bool))
    path=folder/filename(n,None)
    with path.open('xb') as f:
        np.savez_compressed(f,board=t,walking=walk,reference=actual,predicted=pred,match=policy.matches(pred-actual),
                    state_index=j,imu_index=k)
    metrics=dict(source=n,file=path.name,sha256=sha(path),**policy.score((pred-actual)[walk]))
    clock=anchor(observed(raw,int(b['board'][0])),int(b['board'][0]))
    opts={'constant':(4,10),'uniform':(case['default_state_half'],case['default_imu_half']),
            'history':(case['state_half'],case['imu_half'])}
    rows=[];axes=[];lookup={}
    for mode,tick in opts.items():
        if tick not in lookup:
            z=a.engine.run(p.policy_closed.bare(raw),b['board'],b['lag'],0,clock,'both',sensors=tick)
            if mode=='constant':
                coarse=folder.parent/('开发' if n in p.TRAIN else '复验')/(n+'_0_both.npz')
                with np.load(coarse) as orig:
                    for key in ('ticks','sim','mit'):np.testing.assert_array_equal(z[key],orig[key])
            path=folder/filename(n,mode)
            with path.open('xb') as f:np.savez_compressed(f,**z,axis_names=b['axis_names'],order=b['order'])
            lookup[tick]=a.quality(raw,b,0,z),path.name,sha(path)
        evidence,file,h=lookup[tick]
        for horizon,sl in a.windows(b,0,0).items():
            score,rmse=a.score(evidence,*sl)
            key=dict(source=n,variant=mode,horizon=horizon,joint_ms=tick[0]*.5,imu_ms=tick[1]*.5)
            rows.append(dict(**key,**score,file=file,sha256=h))
            axes.extend(dict(**key,joint=k,error=e,limit=l,ok=int(e<=l))for k,e,l in zip(raw['joint_names'],rmse,p.LIMIT,strict=True))
    return metrics,rows,axes


def run(inputs,folder):
    dest=folder/'前史'
    dest.mkdir()
    freeze=folder/'取帧/frozen.json'
    require(sha(folder/'取帧/搜索.csv')==load(freeze)['grid'],'fixed sensor rules')
    guard=load(freeze)['choice']
    choices={n:generate(*source(inputs,n),guard)for n in p.TRAIN+p.TEST}
    write(dest/'choices.json',dict(timing=sha(freeze),code=sha(Path(__file__)),
        plan=sha(a.engine.SCRATCH/'selection.md'),iso='historical exploratory review',cases=choices))
    print(choices,flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(score_one,[(inputs,n,v,dest)for n,v in choices.items()]))
    csv_out(dest/'目标.csv',[r[0] for r in rows])
    csv_out(dest/'自主.csv',[q for r in rows for q in r[1]])
    csv_out(dest/'逐轴.csv',[q for r in rows for q in r[2]])
    for r in rows:print(r[0]['source'],r[0]['active_hits'],r[0]['n'])


if __name__=='__main__':
    *inputs,d=map(Path,sys.argv[1:])
    run(tuple(inputs),d)
