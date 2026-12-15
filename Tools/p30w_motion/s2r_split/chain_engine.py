"""Measure queued JPEG pairs on one CUDA device with one or two independent GPU contexts."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns as now, sleep
from types import SimpleNamespace
import csv,json,os,sys,threading
from s2r_rate.gpu_run import ref,ORIGINAL,BUILD,capture
from s2r_interleave.overlap import Order
import torch

from s2r_isolation.engine import build,digest
from .debt import protect
def trial(arm,dues,jpegs,nets,pool,units,ids,ages,on):
    from policy10 import Patrol10
    serial=arm.startswith('serial')
    slots=1 if serial else 2
    engines=[copy(net) for net in nets[:slots]]
    nets[0].fresh()
    lane=nets[0].lane
    policy=Patrol10()
    lane_turn=Order()
    post_turn=Order()
    tls=threading.local()
    available=iter(range(slots))
    records=[]
    events=[threading.Event() for _ in ids]
    entered=[threading.Event() for _ in ids]
    lag=[None]*len(ids)
    per_slot=[(torch.cuda.Stream(),torch.cuda.Stream()) for _ in range(slots)]

    def work(idx,jobtime):
        if not hasattr(tls,'slot'):
            tls.slot=next(available)
        slot=tls.slot
        net=engines[slot]
        main,other=per_slot[slot]
        t1=now()
        pair=list(pool.map(ref.decode,jpegs[idx]))
        t2=now()
        blocked=False
        if idx:
            if not entered[idx-1].wait(5):raise TimeoutError('prior dispatch')
            blocked=protect(ages[idx-1],lag[idx-1]) if on else ages[idx-1]>=150_000_000
            if blocked and not events[idx-1].wait(5):raise TimeoutError('prior features')
        resume=now()
        lag[idx]=resume-origin-dues[idx]
        entered[idx].set()
        trace={}
        cues=[]
        marks=[]
        def ordered(*args):
            if not marks:
                trace['before_lane']=now()
                lane_turn.enter(idx)
                trace['lane']=now()
            r=lane.one(*args)
            cues.append(ref.camera.f.anonymous(r['tuned']))
            marks.append(now())
            if len(marks)==2:
                lane_turn.leave(idx)
            return r
        net.lane=SimpleNamespace(one=ordered)
        with torch.inference_mode(),torch.cuda.stream(main):
            features=ORIGINAL(net,pair,pool,other,trace)
            main.synchronize()
            other.synchronize()
        feat=now()
        events[idx].set()
        post_turn.enter(idx)
        start=now()
        results=[policy.process(im,*x) for (im,_),x in zip(pair,features,strict=True)]
        views=[dict(camera=m['camera'],sha256=m['sha256'],first=cues[j],full=ref.camera.f.anonymous(d),
                fallback=bool(x[0]['fallback']),ego_valid=bool(ego['valid']))
               for j,((_,m),x,(ego,d)) in enumerate(zip(pair,features,results,strict=True))]
        complete=now()
        order=len(records)
        records.append((idx,complete))
        post_turn.leave(idx)
        # Reference comparison, hashing output checks and CSV I/O are outside service.
        return dict(gated=int(blocked),resume_ns=resume-origin,age_ns=ages[idx],arm=arm,seq=ids[idx],warm=int(idx<8),slot=slot,due_ns=dues[idx],
                    submit_ns=jobtime-origin,begin_ns=t1-origin,decoded_ns=t2-origin,
                    primary_ns=trace['before_lane']-origin,lane_ns=trace['lane']-origin,
                    initial0_ns=marks[0]-origin,initial2_ns=marks[1]-origin,native_ns=trace['native']-origin,
                    feature_ns=feat-origin,post_ns=start-origin,finish_ns=complete-origin,
                    order=order,service_ns=complete-t1,wait_ns=t1-jobtime,latency_ns=complete-jobtime,
                    due_latency_ns=complete-origin-dues[idx],crops=sum(len(f[-1]) for f in features),
                    first0_alarm=int(cues[0]['alarm']),first2_alarm=int(cues[1]['alarm']),
                    full0_alarm=int(views[0]['full']['alarm']),full2_alarm=int(views[1]['full']['alarm']),
                    terminal0=digest(views[0]),terminal2=digest(views[1]),
                    detail0=digest(results[0]),detail2=digest(results[1]))

    tasks=[]
    origin=now()-dues[0]+50_000_000
    for idx,target in enumerate(dues):
        while (wait:=origin+target-now())>0:
            sleep(wait/1e9)
        tasks.append(units.submit(work,idx,now()))
        if idx%100==0:print(arm,idx,len(records),flush=True)
    rows=[f.result() for f in tasks]
    ref.require(len(rows)==len(dues)==len(jpegs)==len(ids) and len(ids) in (392,8082) and all(j==i for j,(i,_) in enumerate(records)),'not ordered')
    print('complete',arm,rows[-1]['finish_ns']/1e9,'seconds',flush=True)
    return rows,origin


