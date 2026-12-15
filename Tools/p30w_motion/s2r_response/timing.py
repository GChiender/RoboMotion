"""Audit prefix forecasts against actual telemetry and free simulation using the same clock."""
from pathlib import Path
import sys
import numpy as np
from .echo import *

def check(path,out):
    out.mkdir()
    src=path/'周期'
    receipt=load(src/'回执.json')
    meta=load(src/'设计.json')
    require(sha(src/'设计.json')==receipt['plan'] and meta['code']==sha(Path(__file__).with_name('echo.py')) and
            meta['source']==sha(src/'预估.csv') and meta['plan']==sha(HERE/'周期计划.md'),'sources')
    rows=[];axes=[];events=[];correspondence=[]
    for keys in (DEV,CHECK):
        for key,raw,args,at in free.source(keys):
            p,=[z for z in meta['inputs'] if z['series']==key]
            repeat.policy_clock.WORK=HERE
            require(p==plan(key,raw,args['t'][0]),'prefix recompute')
            with np.load(path/'前缀'/(key+'.npz')) as ref:
                actual={int(t):int(d) for t,d in zip(ref['event'],ref['hold']) if d}
            for clock in ('fixed','aligned'):
                for variant in ('plain','period','shift'):
                    f=src/f'{key}_{clock}_{variant}.npz'
                    h=sha(f)
                    require(receipt['files'][f.name]==h,'sealed trace')
                    with np.load(f) as fp:z=dict(fp)
                    np.testing.assert_array_equal(z['t'],args['t'])
                    if clock=='fixed' and variant=='plain':
                        old=free.original(key,'full')
                        for field in ('x','mit','tick','loads_N'):np.testing.assert_array_equal(z[field],old[field])
                    tag=dict(series=key,clock=clock,arm=variant)
                    y=score.aligned(raw,z)
                    windows,axis=score.by_time(z,y,tag)
                    total,=[r for r in windows if r['window']=='total']
                    axes.extend(r for r in axis if r['window']=='total')
                    deltas=[]
                    for event,t in at.items():
                        cut=t+np.array([0,400])*MS
                        rt=raw['raw_imu_send_ns']
                        sl=slice(rt.searchsorted(t)-1,rt.searchsorted(cut[-1])+1)
                        real=turns.angles(rt[sl],raw['raw_imu'][sl,6:10],cut)[0]
                        sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],cut)[0]
                        deltas.append(abs(sim-real))
                        events.append(dict(**tag,event=event,real=real,sim=sim,error=sim-real,abs_error=abs(sim-real)))
                    pred={int(z['t'][0]+tick*STEP):int(d) for tick,d in z['sample'] if d}
                    # Distinct firmware invocations are spaced at least 10 ms apart.
                    hit=same=0
                    if clock=='aligned':
                        matched=set()
                        for t,age in pred.items():
                            nearest=min(actual,key=lambda u:abs(u-t))
                            ok=abs(nearest-t)<2*MS
                            if ok:
                                require(nearest not in matched,'duplicate association')
                                hit+=1
                                same+=int(age==actual[nearest])
                                matched.add(nearest)
                        correspondence.append(dict(**tag,predicted=len(pred),actual=len(actual),paired=hit,
                            exact_age=same,false_alarm=len(pred)-hit,missed=len(actual)-hit))
                    rows.append(dict(**total,stop=np.mean(deltas),worst_stop=max(deltas),holds=len(pred),
                        source='周期/'+f.name,digest=h))
    for name,arr in [('轨迹',rows),('逐轴',axes),('切换',events),('命中',correspondence)]:table(out,name,arr)
    print('timing',len(rows),len(axes),len(events),len(correspondence))
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
