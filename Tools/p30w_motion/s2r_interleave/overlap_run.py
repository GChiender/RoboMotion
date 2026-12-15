"""Measure queued JPEG pairs on one CUDA device with one or two independent GPU contexts."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns as now, sleep
from types import SimpleNamespace
import csv,json,os,sys,threading
from s2r_rate.gpu_run import ref,ORIGINAL,BUILD,capture
from .overlap import ARMS,Order
import torch

def build():
    torch.manual_seed(191)
    base,warm,meta=BUILD(ref.VISION)
    meta.pop('warmup')
    for name in ('main','aux'):
        fixed=getattr(base,name)
        (fixed.graph,fixed.out,fixed.mod),meta[name]=capture(fixed)
    torch.cuda.synchronize()
    return base,meta


def digest(value):
    return sha256(ref.canonical(value).encode()).hexdigest()


def trial(arm,dues,jpegs,nets,pool,units):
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
        return dict(arm=arm,seq=idx+4465,warm=int(idx<8),slot=slot,due_ns=dues[idx],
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
    ref.require(len(rows)==584 and all(j==i for j,(i,_) in enumerate(records)),'not ordered')
    print('complete',arm,rows[-1]['finish_ns']/1e9,'seconds',flush=True)
    return rows


def run(dest,clock):
    ref.camera.offline()
    dest.mkdir()
    times=json.loads(clock.read_text())
    pairs,hashes=ref.camera.batches()
    jpegs=[ref.packed(p) for p in pairs[4465:5049]]
    assert all(all(m['sequence']==j+4465 for b,m in pair) for j,pair in enumerate(jpegs))
    print('source checked',len(hashes),len(jpegs),flush=True)
    nets=[]
    meta=dict(cpu=sorted(os.sched_getaffinity(0)),clock=ref.digest(clock),
              manifest=ref.camera.f.MANIFEST,units=[])
    for _ in range(2):
        t=now()
        net,record=build()
        record['setup_ns']=now()-t
        nets.append(net)
        meta['units'].append(record)
        print('worker ready',record['setup_ns']/1e9,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for arm in ARMS:
            with ThreadPoolExecutor(max_workers=1 if arm.startswith('serial') else 2) as units:
                rows=trial(arm,times[arm.lstrip('abcdefghijklmnopqrstuvwxyz')],jpegs,nets,pool,units)
            with (dest/(arm+'.csv')).open('x') as fp:
                w=csv.DictWriter(fp,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    meta['implementation']={k:ref.digest(Path(__file__).with_name(k)) for k in ('overlap.py','overlap_run.py')}
    meta['prior']={k:ref.digest(Path(__file__).parent.parent/'s2r_rate'/k) for k in
                   ('gpu.py','gpu_run.py','gpu_grid.py')}
    meta['split']=ref.digest(Path(ref.__file__))
    with (dest/'启动.json').open('x') as fp:json.dump(meta,fp,indent=2)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
