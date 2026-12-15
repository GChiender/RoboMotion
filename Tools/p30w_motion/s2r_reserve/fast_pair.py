"""V10 comparison using the frozen detector, inside a CPU-limited offline process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns as now
import csv, hashlib, json, os, sys
import numpy as np

from s2r_visibility.scene_replay import camera, VISION, D, HASH, digest, read, require
from .fast_core import same, canonical


def packed(pair):
    items = []
    for m in pair:
        src = camera.f.SOURCE/'同步影像'/m['camera']/('%07d.mjpg'%m['segment'])
        with src.open('rb') as f:
            f.seek(m['offset_bytes'])
            buf = f.read(m['length_bytes'])
        require(len(buf) == m['length_bytes'] and buf.startswith(b'\xff\xd8') and buf.endswith(b'\xff\xd9'), 'jpeg')
        items.append((buf, m))
    return items


def decode(item):
    import cv2
    buf,m=item
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR_RGB)
    require(im.shape==(720,1280,3),'image')
    meta={k:m[k] for k in ('camera','segment','idx','boot_id','pts','sequence')}
    meta['sha256']=hashlib.sha256(buf).hexdigest()
    return im,meta


def split(net, pair, pool, stream, trace):
    """Overlap current-pair secondary detection with the primary detector and lane logic.
    Auxiliary crop passes, all NMS and the sequential temporal tracker are preserved.
    """
    import overlap9 as v
    torch=v.torch
    images=[im for im,_ in pair]

    @torch.inference_mode()
    def secondary():
        with torch.cuda.stream(stream):
            net.dense.launch(images)
            native=net.dense.finish()
            trace['native']=now()
            return native

    aux=pool.submit(secondary)
    sm=[v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA) for im in images]
    lg,bb,maps,attr,heat,dist=net.batch(sm+v.reflect(sm),net.main)
    scores=torch.stack([lg[:,:,s].amax(-1) for s in net.enc.ids],-1).float().sigmoid()
    pos=bb[:,:,:2];rad=bb[:,:,2:]/2
    corners=torch.cat((pos-rad,pos+rad),-1).float().clamp(0,1)
    tensor,maps,attr=[t.to('cpu',non_blocking=True) for t in (torch.cat((corners,scores),-1),maps,attr)]
    torch.cuda.current_stream().synchronize()
    old=v.decode_cpu(tensor,v.CLASSES,.18,8)
    maps=maps.float().numpy();attr=attr.float().numpy()
    props=list(v.merged([(old[j],maps[j],attr[j%2],[]) for j in range(4)]))
    bases=[net.lane.one((im,r['camera'],r['pts'],r['boot_id']),props[j]) for j,(im,r) in enumerate(pair)]
    person=v.decode_head(heat,dist)
    native=aux.result()
    crops=[];owner=[];regions=[[] for _ in pair]
    for i,ns in enumerate(native):
        for b in v.seats(ns):
            x,y,u,z=v.rect(b)
            crops.append((v.cv2.resize(images[i][y:z,x:u],net.aux.size,interpolation=v.cv2.INTER_LINEAR),b))
            owner.append(i)
    for a in range(0,len(crops),2):
        slots=crops[a:a+2];lg2,bb2=net.batch([t for t,b in slots],net.aux)
        proposals=v.decode(lg2,bb2,net.query.ids,v.QUEST,.10,4,slots)
        for j,obs in enumerate(proposals):
            regions[owner[a+j]].append(dict(seat=slots[j][1],objects=obs))
    return [(dict(**m,fallback=bases[j]['fallback']),bases[j]['tuned'],
             dict(rcnn=native[j],b=person[j],flip=v.restore(person[j+2])),regions[j]) for j,(_,m) in enumerate(pair)]


def run(out, arms):
    camera.offline()
    start=now()
    require(len(os.sched_getaffinity(0))<=4,'CPU limit')
    require(digest(D/'gpu.jsonl')==HASH[D/'gpu.jsonl'],'lock')
    gpu=read(D/'gpu.jsonl')
    pairs,hashes=camera.batches()
    checked=now()
    print('sources',len(hashes), flush=True)
    net,warm,meta=camera.setup(VISION)
    from policy10 import Patrol10
    import torch
    stream=torch.cuda.Stream()
    torch.cuda.synchronize()
    setup=now()
    print('setup',meta['graphs'],flush=True)
    net.fresh()
    policy=Patrol10()
    warming=[]
    for pair in warm:
        begin=now()
        for (im,_),x in zip(pair,net.eval(pair),strict=True):
            policy.process(im,*x)
        torch.cuda.synchronize()
        warming.append(now()-begin)
    meta.pop('warmup')
    meta.update(check_ns=checked-start,setup_ns=setup-checked,warm_ns=warming,
                manifest=camera.f.MANIFEST, tape=HASH[D/'gpu.jsonl'],code=digest(Path(__file__)),
                cpu=sorted(os.sched_getaffinity(0)))
    (out/'启动.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    with ThreadPoolExecutor(max_workers=2) as pool, (out/'逐对.csv').open('x') as fp:
        writer=None
        for arm in arms:
            net.fresh()
            policy=Patrol10()
            fn=net.lane.one
            def watch(*args,**kw):
                r=fn(*args,**kw)
                cues.append(camera.f.anonymous(r['tuned']))
                marks.append(now())
                return r
            net.lane.one=watch
            for seq in range(4465,5049):
                trace={};marks=[];cues=[]
                before=now()
                buf=packed(pairs[seq])
                begin=now()
                fast=arm.startswith('split')
                pair=list((pool.map if fast else map)(decode,buf))
                decoded=now()
                if fast:
                    with torch.inference_mode():
                        p=split(net,pair,pool,stream,trace)
                else:
                    p=net.eval(pair)
                feat=now()
                results=[policy.process(im,*x) for (im,_),x in zip(pair,p,strict=True)]
                torch.cuda.synchronize()
                views=[dict(camera=m['camera'],sha256=m['sha256'],first=cues[j],full=camera.f.anonymous(d),
                            fallback=bool(x[0]['fallback']),ego_valid=bool(ego['valid']))
                       for j,((_,m),x,(ego,d)) in enumerate(zip(pair,p,results,strict=True))]
                done=now()
                entry=dict(arm=arm,seq=seq,warm=int(seq<4473),read_ns=begin-before,decode_ns=decoded-begin,
                           first0_ns=marks[0]-begin,first2_ns=marks[1]-begin,feature_ns=feat-begin,
                           native_ns=trace.get('native',begin)-begin,done_ns=done-begin,service_ns=done-begin,
                           crops=sum(len(x[-1]) for x in p))
                require(gpu[seq]['seq']==seq,'index')
                for j,(view,r) in enumerate(zip(views,gpu[seq]['views'],strict=True)):
                    tag=str(j*2)
                    require(view['camera']==r['camera']=='video'+tag and view['sha256']==r['sha256'],'identity')
                    for field in ('first','full','fallback','ego_valid'):
                        entry[field+tag+'_match']=int(same(view[field],r[field]))
                    for field in ('first','full'):
                        entry[field+tag+'_alarm']=int(view[field]['alarm'])
                    entry['terminal'+tag]=hashlib.sha256(canonical(view).encode()).hexdigest()
                    entry['detail'+tag]=hashlib.sha256(canonical(results[j]).encode()).hexdigest()
                if writer is None:
                    writer=csv.DictWriter(fp,fieldnames=list(entry))
                    writer.writeheader()
                writer.writerow(entry)
                if seq%64==0 or seq in (4465,4473,5048):
                    fp.flush()
                    print(arm,seq,entry['service_ns']/1e6,entry['crops'],entry['full0_match'],entry['full2_match'],flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:] or ['base','split','split2','base2'])
