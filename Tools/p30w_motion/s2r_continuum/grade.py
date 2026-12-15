"""Audit distinct physical runs and recompute timing directly from the two origin logs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_rate import grade, capture
from s2r_rate.grade import RAW,SETS,PINS,read,source,route,CAM,rows,MS,JOBS,run,resume,check,resume_check,long_check,save,require
from s2r_isolation import audit
from . import trial,clock
from .clock import HERE,sha

@lru_cache(None)
def reconstruct(arm):
    block=rows(clock.path(arm))[8:]
    require(len(block)==8074 and all(int(r['seq'])==(4473+i)%5301 for i,r in enumerate(block)),'timing block')
    raw=read(RAW/SETS['B'][0]/'同步影像/video2/0000001.jsonl',pin=PINS['video2/0000001.jsonl'])
    data=[json.loads(s) for s in raw.splitlines()][6:]
    t=np.array([r['v4l2_mono_ns'] for r in data])
    dt=np.array([r['board_dequeue_mono_ns'] for r in data])-t
    tr=np.asarray(source()[7:])
    table=route.original(CAM)[7:]
    seen=[];withheld=False
    last=-20*MS
    for i in range(20000):
        cycle,j=divmod(i*2,len(data)-1)
        k=i%len(tr)
        front=int(t[j]-t[0]+cycle*(t[-1]-t[0])+tr[0,0]-tr[0,1])
        rear=front+int(tr[k,1]-tr[k,0])
        q=max(front+int(dt[j]),rear+int(dt[j+1]))
        x=table[k]
        network=x['age_ns']-(x['ready_ns']-x['received_ns'])-int(max(tr[k,2:])-tr[k,0])
        arrival=q+network
        if i==0:origin=arrival
        b=block[i]
        if i<len(block):
            require(arrival-origin==int(b['due_ns']),'measurement arrival')
        inject=arm!='fresh' and i+7==2755
        withheld |= inject
        when=arrival+int(b['due_latency_ns'])
        if inject:
            last_tick=(seen[-1][1]-seen[-1][-1]+250*MS)//(20*MS)*(20*MS)
            require(when<=last_tick==184000*MS,'deadline')
            when=last_tick+int(arm=='over')
        last=max(last+20*MS,when)
        seen.append((i+7,front,rear,q,last,x['conversion_ns']))
        if rear>540000*MS:break
    require(seen==list(trial.schedule(arm).values()),'independent clock')
    return np.array(seen),trial.expiration(seen)

def early(root,tag,s,f,doc,v):
    if doc['fault']=='image_deadline' and np.flatnonzero(v[:,18])[0]*20<=3000:
        with patch.object(check,'setup',lambda *_:resume_check.setup(s,tag)):
            r=check.monitor(root,'native',s,f,doc,v)
        file=root/'单穿/pause.npz'
        with np.load(file) as a:require(a['history'].shape==(0,7),'unexpected handoff')
        return dict(r,wait_sha=sha(file),wait_ticks=0,timeout_ms=None,motion_allowed_ms=None,graph_held_ms=0)
    return check.monitor(root,tag,s,f,doc,v)

def score(job):
    base,arm,s,k=job
    table,expected=reconstruct(arm)
    with trial.register(s,k,arm,independent=True),resume.settings(),patch.multiple(audit,registration=run.registration,monitor=early),patch.multiple(
         check,setup=resume_check.setup,periods=long_check.lagged,profile=lambda _:table,wait_proof=grade.audit_wait):
        row,cross,visits=audit.score(base,s,k,expected)
    ref=next(r for r in rows(clock.PREVIOUS/'评估ahead/执行.csv') if r['site']==s)
    require(ref['shape_sha256']==row['shape_sha256'] and ref['route_sha']==row['route_sha'],'site binding')
    n=row['checked']
    row.update(arm=arm,scale=clock.resolution(arm),prior=ref["trace"],measured=n,extrapolated=0,synthetic_stall=int(arm!="fresh"),expected_ms=expected)
    return row,cross,visits

def main(base,arm,dest,sites):
    selected=[(base,arm,s,k) for s,k in JOBS if not sites or s in sites]
    results=[]
    with ProcessPoolExecutor(min(8,len(selected))) as pool:
        for row in pool.map(score,selected):
            print(row[0]['site'],row[0]['reason'],row[0]['fault_ms'],row[0]['checked'],flush=True)
            results.append(row)
    dest.mkdir()
    for name,values in [('执行',[x for x,c,v in results]),('到站',[w for x,c,v in results for w in v]),
                        ('横穿',[c for x,c,v in results if c])]:
        if values:save(dest,name,values)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),sys.argv[4:])
