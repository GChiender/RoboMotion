"""Offline design sensitivity. Durations and geometry are separately versioned."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from .clock import model,END,MS,TTL,CALL,HERE,require,delivered
from .measured import measurements,stream
from s2r_linkbudget.phase import coverage
from s2r_unified.audit import save

def summary(rows):
    require(len(rows)>1,'insufficient length')
    begin=rows[0]
    x=rows[1:]
    spans=coverage([(r['commit'],r['prior']+TTL) for r in x])
    bad=sum(a['late'] for a in x)
    misses=next((r for r in rows if r['late']),None)
    limiting=min(x,key=lambda a:a['margin_ns'])
    require(bad==spans[0][-1] and sum(y-x for x,y,n in spans)==CALL,'phase consistency')
    return dict(frames=len(rows),first_ms=begin['use']//MS,opening_late=begin['late'],
        n=len(x),missed=bad,first_miss=misses['seq'] if misses else None,
        worst_seq=limiting['seq'],reserve_ns=limiting['margin_ns'],
        min_missed=min(v[2] for v in spans),max_missed=max(v[2] for v in spans),
        available_ns=sum(b-a for a,b,n in spans if n==0),
        queue_ns=max(a['wait'] for a in rows),queued=sum(a['wait']>0 for a in rows),
        blocked_ns=max(a['commit']-a['finish'] for a in rows),
        terminal_after_limit=sum(a['commit']>END for a in rows),
        p95_ns=int(np.percentile([r['use']-r['front'] for r in rows],95,method='higher')))

def grid(dest):
    dest.mkdir()
    selections={(1,None,3,4,'history'):'三十',(2,10,2,4,'history'):'十五',(2,None,2,4,'slower'):'候选'}
    metrics=[]
    gpu=measurements(HERE.parent/'gpu/正式')
    def evaluate(step,tx,n,tail,name):
        key=(step,tx,n,tail,name)
        calc=model(step,tx,n,tail) if name=='history' else stream(gpu[name],n,tx,step,tail)
        frames=[r for r in calc if r['rear']<=END]
        series=selections.get(key,'')
        item=dict(series=series,hz=30//step,transfer='D' if tx is None else str(tx),
                  lanes=n,tail=tail,arm=name,**summary(frames))
        metrics.append(item)
        if series:
            save(dest,series,frames)
            print(series,item,flush=True)
    for param in product((1,2,3),(None,20,10),range(1,5),(0,4,10,20)):
        evaluate(*param,'history')
    for step,tx,n,arm in product((1,2,3),(None,20,10),range(1,4),gpu):
        evaluate(step,tx,n,4,arm)
    require(len(metrics)==279 and sum(bool(r['series']) for r in metrics)==3,'grid size')
    save(dest,'扫查',metrics)
    # Shift the short measured sequence against the longer synthetic cadence.
    # This is an empirical sensitivity, not a held-out camera clock.
    align=[]
    src=[r for r in model(2,None,2,4) if r['rear']<=END]
    a=np.array([r['rx'] for r in src])
    rx=np.maximum.accumulate(a)
    before=np.array([r['prior'] for r in src])
    for label in ('splitB1','splitB2','slower'):
        costs=np.asarray(gpu[label])
        for lanes in [1,2]:
            require(costs.max()<np.min(rx[2:]-rx[:-2]) or lanes==1 or
                    costs.max()<np.min(a[3:]-a[:-3]),'duration')
            first=np.arange(len(costs))
            busy=np.full((len(costs),lanes),-10**12,dtype=np.int64)
            handoff=busy[:,0].copy()
            commit=handoff.copy()
            counter=np.zeros(len(costs),dtype=np.int64)
            minimum=np.zeros(len(costs),dtype=np.int64)+10**12
            for i,t in enumerate(rx):
                index=busy.argmin(1)
                end=np.maximum(t,busy[first,index])+costs[(first+i)%len(costs)]
                busy[first,index]=end
                handoff=np.maximum(end,handoff)+4*MS
                commit=np.maximum(handoff,commit+CALL)
                counter+=commit>((before[i]+TTL)//CALL)*CALL
                minimum=np.minimum(minimum,before[i]+TTL-CALL-commit)
            direct=next(r for r in metrics if r['arm']==label and r['hz']==15 and r['lanes']==lanes and r['transfer']=='D')
            require(int(counter[0])==direct['missed']+direct['opening_late'],'alignment')
            for offset in first:
                align.append(dict(arm=label,lanes=lanes,offset=int(offset),missed=int(counter[offset]),min_with_open_ns=int(minimum[offset])))
    save(dest,'相移',align)
if __name__=='__main__':grid(Path(sys.argv[1]))
