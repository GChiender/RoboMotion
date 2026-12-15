"""Replay frozen V10 in paired and independently dispatched main-detector modes, never publishing."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
from threading import Thread
from queue import SimpleQueue
from s2r_visibility.scene_replay import camera,VISION,D,HASH,digest,read,require
from s2r_reserve.fast_core import same,canonical
from .stream_core import dispatch

now=time.monotonic_ns

def first(net,single,item):
    import overlap9 as v
    im,m=item
    sm=[v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA)]
    lg,bb,maps,attr,heat,dist=net.batch(sm+v.reflect(sm),single)
    old=v.decode(lg,bb,net.enc.ids,v.CLASSES,.18,8)
    maps=maps.float().cpu().numpy()
    attr=attr.float().cpu().numpy()
    props=next(v.merged([(old[j],maps[j],attr[0],[]) for j in range(2)]))
    base=net.lane.one((im,m['camera'],m['pts'],m['boot_id']),props)
    return base,v.decode_head(heat,dist)

def complete(net,pair,parts):
    import overlap9 as v
    images=[im for im,m in pair]
    net.dense.launch(images)
    native=net.dense.finish()
    crops=[];owner=[];regions=[[],[]]
    for i,ns in enumerate(native):
        for box in v.seats(ns):
            x,y,u,z=v.rect(box)
            crops.append((v.cv2.resize(images[i][y:z,x:u],net.aux.size,interpolation=v.cv2.INTER_LINEAR),box))
            owner.append(i)
    for a in range(0,len(crops),2):
        slots=crops[a:a+2]
        lg,bb=net.batch([im for im,_ in slots],net.aux)
        proposals=v.decode(lg,bb,net.query.ids,v.QUEST,.10,4,slots)
        for j,obs in enumerate(proposals):
            regions[owner[a+j]].append(dict(seat=slots[j][1],objects=obs))
    return [(dict(**m,fallback=parts[j][0]['fallback']),parts[j][0]['tuned'],
             dict(rcnn=native[j],b=parts[j][1][0],flip=v.restore(parts[j][1][1])),regions[j])
            for j,(_,m) in enumerate(pair)]

def play(arm,pairs,gpu,net,one,fp):
    import torch
    from policy10 import Patrol10
    net.fresh()
    mode=arm.startswith('one')
    policy=Patrol10()
    original=net.lane.one
    def watch(frame,pred):
        r=original(frame,pred)
        j=int(frame[1][-1])//2
        heads[j]=camera.f.anonymous(r['tuned'])
        marks[j]=now()-shift
        return r
    net.lane.one=watch
    start=4465
    rx=[[f['host_rx_mono_ns'] for f in pair] for pair in pairs[start:5049]]
    inbox=SimpleQueue();decoded=SimpleQueue()
    base=now()+200_000_000
    shift=base-min(min(row) for row in rx)
    jobs=camera.schedule(rx,base)
    def sender():
        for at,k,j in jobs:
            while (dt:=at-now())>0:time.sleep(dt/1e9)
            inbox.put((start+k,j,now()-shift))
    def worker():
        try:
            for _ in jobs:
                i,j,arr=inbox.get()
                begin=now()-shift
                data=camera.f.decode([pairs[i][j]])[0]
                decoded.put((i,j,arr,begin,now()-shift,data))
        except BaseException as ex:decoded.put(ex)
    send=Thread(target=sender,daemon=True);cpu=Thread(target=worker,daemon=True)
    send.start();cpu.start()
    pending={}
    with torch.inference_mode():
        for i in range(start,5049):
            heads={};marks={};parts={};starts={}
            batch=pending.setdefault(i,{})
            while True:
                for j in dispatch({j:r[4] for j,r in batch.items()},mode):
                    if mode and j not in parts:
                        starts[j]=now()-shift
                        parts[j]=first(net,one,batch[j][-1])
                if len(batch)==2:break
                r=decoded.get()
                if isinstance(r,BaseException):raise r
                slot=pending.setdefault(r[0],{})
                require(r[0]>=i and r[1] not in slot,'duplicate')
                slot[r[1]]=r
            del pending[i]
            images=[batch[j][-1] for j in (0,1)]
            if mode:features=complete(net,images,parts)
            else:
                starts={0:now()-shift};starts[1]=starts[0]
                features=net.eval(images)
            results=[policy.process(im,*x) for (im,_),x in zip(images,features,strict=True)]
            torch.cuda.synchronize()
            views=[dict(camera=m['camera'],sha256=m['sha256'],first=heads[j],full=camera.f.anonymous(d),
                        fallback=bool(x[0]['fallback']),ego_valid=bool(ego['valid']))
                   for j,((_,m),x,(ego,d)) in enumerate(zip(images,features,results,strict=True))]
            done=now()-shift
            row=dict(arm=arm,seq=i,warm=int(i<4473),shift_ns=shift,done_ns=done)
            for j,(v,ref) in enumerate(zip(views,gpu[i]['views'],strict=True)):
                require(v['camera']==ref['camera'] and v['sha256']==ref['sha256'],'source')
                due,arr,beg,end,infer,tip=rx[i-start][j],*batch[j][2:5],starts[j],marks[j]
                require(due<=arr<=beg<end<=infer<=tip<=done,'causality')
                for key,value in dict(due_ns=due,arr_ns=arr,begin_ns=beg,end_ns=end,infer_ns=infer,
                    first_ns=tip,alarm=int(v['first']['alarm']),people=int(bool(v['first']['near'] or v['first']['uncertain'])),
                    final=int(v['full']['alarm']),match_first=int(same(v['first'],ref['first'])),
                    match_full=int(same(v['full'],ref['full'])),match_view=int(same(v,ref)),
                    detail=hashlib.sha256(canonical(results[j]).encode()).hexdigest(),
                    signature=hashlib.sha256(canonical(v).encode()).hexdigest()).items():
                    row['v%d_'%(j*2)+key]=value
            if i==start:
                writer=csv.DictWriter(fp,fieldnames=list(row))
                if not fp.tell(): writer.writeheader()
            writer.writerow(row)
            if i%128==0 or i in (4465,4473,5048):
                fp.flush()
                print(arm,i,(done-max(rx[i-start]))/1e6,row['v0_match_view'],row['v2_match_view'],flush=True)
    send.join();cpu.join()
    require(not pending and decoded.empty() and inbox.empty(),'incomplete')

def run(dest):
    camera.offline()
    require(len(os.sched_getaffinity(0))<=5,'limit CPUs')
    require(digest(D/'gpu.jsonl')==HASH[D/'gpu.jsonl'],'locked baseline')
    gpu=read(D/'gpu.jsonl')
    pairs,checks=camera.batches()
    net,warm,meta=camera.setup(VISION)
    import torch,overlap9 as v
    one=v.Fixed(net.screen,2,False,True)
    v.specialize(one)
    (one.graph,one.out,one.mod),audit=camera.recapture(one,camera.make_op())
    with torch.inference_mode():
        for pair in warm:
            net.eval(pair)
            parts=[first(net,one,image) for image in pair]
            complete(net,pair,parts)
        torch.cuda.synchronize()
    meta.pop('warmup')
    meta.update(single=audit,code=digest(Path(__file__)),manifest=camera.f.MANIFEST,reference=HASH[D/'gpu.jsonl'],
                cpu=sorted(os.sched_getaffinity(0)),arms=['pair1','one1','one2','pair2'])
    with (dest/'启动.json').open('x') as fp:json.dump(meta,fp,indent=2)
    with (dest/'逐路.csv').open('x') as fp:
        for arm in meta['arms']:play(arm,pairs,gpu,net,one,fp)
if __name__=='__main__':run(Path(sys.argv[1]))
