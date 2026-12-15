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
from s2r_headstart.flow import schedule
from s2r_headstart.engine import split as baseline
from .pipeline import HostReady
def split(net, pair, pool, stream, trace, sm):
    """Overlap current-pair secondary detection with the primary detector and lane logic.
    Auxiliary crop passes, all NMS and the sequential temporal tracker are preserved.
    """
    import overlap9 as v
    torch=v.torch
    images=[im for im,_ in pair]
    fence=HostReady()

    @torch.inference_mode()
    def secondary():
        with torch.cuda.stream(stream):
            net.dense.launch(images)
            native=net.dense.finish()
            trace['native']=now()
            crops=[];owner=[];regions=[[] for _ in pair]
            for i,ns in enumerate(native):
                for b in v.seats(ns):
                    x,y,u,z=v.rect(b)
                    crops.append((v.cv2.resize(images[i][y:z,x:u],net.aux.size,interpolation=v.cv2.INTER_LINEAR),b))
                    owner.append(i)
            trace['prepared']=now()
            fence.wait()
            trace['released']=now()
            for a in range(0,len(crops),2):
                slots=crops[a:a+2];lg2,bb2=net.batch([t for t,b in slots],net.aux)
                proposals=v.decode(lg2,bb2,net.query.ids,v.QUEST,.10,4,slots)
                ref.require(len(proposals)==len(slots),"missing crop")
                for j,obs in enumerate(proposals):
                    regions[owner[a+j]].append(dict(seat=slots[j][1],objects=obs))
            stream.synchronize()
            trace['regions']=now()
            return native,regions

    aux=pool.submit(secondary)
    try:
        lg,bb,maps,attr,heat,dist=net.batch(sm+v.reflect(sm),net.main)
        scores=torch.stack([lg[:,:,s].amax(-1) for s in net.enc.ids],-1).float().sigmoid()
        pos=bb[:,:,:2];rad=bb[:,:,2:]/2
        corners=torch.cat((pos-rad,pos+rad),-1).float().clamp(0,1)
        tensor,maps,attr=[t.to('cpu',non_blocking=True) for t in (torch.cat((corners,scores),-1),maps,attr)]
        torch.cuda.current_stream().synchronize()
    except BaseException:
        fence.reject()
        raise
    trace['copied']=now()
    fence.publish()
    old=v.decode_cpu(tensor,v.CLASSES,.18,8)
    maps=maps.float().numpy();attr=attr.float().numpy()
    props=list(v.merged([(old[j],maps[j],attr[j%2],[]) for j in range(4)]))
    bases=[net.lane.one((im,r['camera'],r['pts'],r['boot_id']),props[j]) for j,(im,r) in enumerate(pair)]
    person=v.decode_head(heat,dist)
    native,regions=aux.result()
    return [(dict(**m,fallback=bases[j]['fallback']),bases[j]['tuned'],
             dict(rcnn=native[j],b=person[j],flip=v.restore(person[j+2])),regions[j]) for j,(_,m) in enumerate(pair)]


def trial(arm,dues,jpegs,nets,pool,units,ids,clocks,on,parallel):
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
    gpu_turn=Order()
    per_slot=[(torch.cuda.Stream(),torch.cuda.Stream()) for _ in range(slots)]

    def work(idx,jobtime,jobs):
        if not hasattr(tls,'slot'):
            tls.slot=next(available)
        slot=tls.slot
        net=engines[slot]
        main,other=per_slot[slot]
        t1=now()
        pair,small,sides=zip(*(f.result(timeout=5) for f in jobs))
        t2=now()
        gpu_turn.enter(idx)
        resume=now()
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
            features=(split if parallel else baseline)(net,pair,pool,other,trace,list(small))
            main.synchronize()
            other.synchronize()
        feat=now()
        gpu_turn.leave(idx)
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
        return dict(parallel=int(parallel),**{key+'_ns':trace[key]-origin if parallel else ''
                       for key in ('prepared','released','regions','copied')},early=on,resume_ns=resume-origin,**sides[0],**sides[1],arm=arm,seq=ids[idx],warm=int(idx<8),slot=slot,due_ns=dues[idx],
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

    import overlap9 as v
    def preprocess(i,k):
        key='rear' if k==0 else 'front'
        started=now()-origin
        im,r=ref.decode(jpegs[i][k])
        decoded=now()-origin
        ref.require(r['camera']=='video'+str(k*2) and started>=clocks[i][k],'incomplete side')
        small=v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA)
        metrics={key+'_'+field+'_ns':value for field,value in zip(
            ['due','start','decode','end'],[clocks[i][k],started,decoded,now()-origin])}
        return (im,r),small,metrics
    origin=now()-min(clocks[0])+50_000_000
    def until(target):
        while (delay:=origin+target-now())>0:sleep(delay/1e9)
    def submit(i,jobs):
        task=units.submit(work,i,now(),jobs)
        if i%200==0:print(arm,i,len(records),flush=True)
        return task
    tasks=schedule(clocks,until,lambda i,k:pool.submit(preprocess,i,k),submit)
    rows=[f.result() for f in tasks]
    ref.require(len(rows)==len(dues)==len(jpegs)==len(ids) and len(ids) in (392,8082) and all(j==i for j,(i,_) in enumerate(records)),'not ordered')
    print('complete',arm,rows[-1]['finish_ns']/1e9,'seconds',flush=True)
    return rows,origin


