"""D log arrival-paced V10. No device access or network. Store hashes, no detections or images."""
import json,csv,sys,time,hashlib,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns as now
from s2r_reserve.fast_pair import packed,decode,camera,VISION,D,HASH,digest,read,require,canonical
from .stages import MS,ARMS,slots

def evaluate(net,pair,staged):
    # V9 overlap9.Paired.eval after moving only the input transforms out of the critical path.
    import overlap9 as v
    torch=v.torch
    images=[im for im,_ in pair]
    x=staged.cuda(non_blocking=True).permute(0,3,1,2).float().div_(255.)
    lg,bb,maps,attr,heat,dist=net.main.run((x-net.eng.mean)/net.eng.std)
    scores=torch.stack([lg[:,:,s].amax(-1) for s in net.enc.ids],-1).float().sigmoid()
    pos=bb[:,:,:2];rad=bb[:,:,2:]/2
    corners=torch.cat((pos-rad,pos+rad),-1).float().clamp(0,1)
    outputs=[t.to('cpu',non_blocking=True) for t in (torch.cat((corners,scores),-1),maps,attr)]
    ready=torch.cuda.Event();ready.record()
    net.dense.launch(images)
    ready.synchronize()
    tensor,maps,attr=outputs
    old=v.decode_cpu(tensor,v.CLASSES,.18,8)
    maps=maps.float().numpy();attr=attr.float().numpy()
    props=list(v.merged([(old[j],maps[j],attr[j%2],[]) for j in range(4)]))
    bases=[net.lane.one((im,r['camera'],r['pts'],r['boot_id']),props[j]) for j,(im,r) in enumerate(pair)]
    person=v.decode_head(heat,dist)
    native=net.dense.finish()
    crops=[];owner=[];regions=[[] for _ in pair]
    for i,ns in enumerate(native):
        for b in v.seats(ns):
            x,y,u,z=v.rect(b)
            crops.append((v.cv2.resize(images[i][y:z,x:u],net.aux.size,interpolation=v.cv2.INTER_LINEAR),b))
            owner.append(i)
    for a in range(0,len(crops),2):
        chunk=crops[a:a+2]
        lg2,bb2=net.batch([t for t,b in chunk],net.aux)
        proposals=v.decode(lg2,bb2,net.query.ids,v.QUEST,.10,4,chunk)
        for j,obs in enumerate(proposals):regions[owner[a+j]].append(dict(seat=chunk[j][1],objects=obs))
    return [(dict(**m,fallback=bases[j]['fallback']),bases[j]['tuned'],
             dict(rcnn=native[j],b=person[j],flip=v.restore(person[j+2])),regions[j]) for j,(_,m) in enumerate(pair)]

def packet(item,due,j,buffer):
    import overlap9 as v
    while (dt:=due-now())>0:time.sleep(dt/1e9)
    t0=now()
    im,r=decode(item)
    t1=now()
    if buffer is not None:
        i,k=slots(j)
        a=v.cv2.resize(im,v.SIZE,interpolation=v.cv2.INTER_AREA)
        buffer[i]=a
        buffer[k]=a[:,::-1]
    return (im,r),(t0,t1,now())

def hashed(obj):return hashlib.sha256(canonical(obj).encode()).hexdigest()

def launch(dest,stop=5049):
    camera.offline()
    require(len(os.sched_getaffinity(0))<=4 and digest(D/'gpu.jsonl')==HASH[D/'gpu.jsonl'],'source or cpu')
    reference=read(D/'gpu.jsonl')
    rows,_=camera.batches()
    dest.mkdir()
    net,warm,meta=camera.setup(VISION)
    import overlap9 as v
    from policy10 import Patrol10
    torch=v.torch
    require(digest(Path(v.__file__))=='84805cd12cb4d12f2b7c8641c57f8377239ac8c5e8c797e6f517c8f80f54c2de','detector code')
    meta.pop('warmup')
    begin=4465
    data={k:packed(rows[k]) for k in range(begin,stop)}
    ring=[torch.empty((4,v.SIZE[1],v.SIZE[0],3),dtype=torch.uint8,pin_memory=True) for _ in range(4)]
    buffers=[a.numpy() for a in ring]
    meta.update(sha=digest(Path(__file__)),cpu=sorted(os.sched_getaffinity(0)),tap=HASH[D/'gpu.jsonl'],shape=list(ring[0].shape))
    (dest/'setup.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    net.fresh()
    pol=Patrol10()
    for pair in warm:
        for (im,m),z in zip(pair,net.eval(pair),strict=True):pol.process(im,*z)
    torch.cuda.synchronize()
    finish=net.dense.finish
    def track():
        ans=finish()
        marks['secondary']=now()-shift
        return ans
    net.dense.finish=track
    print('warm',v.SIZE,meta['gpu'],flush=True)
    with ThreadPoolExecutor(1) as left,ThreadPoolExecutor(1) as right,(dest/'benchmark.csv').open('x') as out,torch.inference_mode():
        writer=None
        for arm in ARMS:
            net.fresh();pol=Patrol10()
            lane=net.lane.one
            def watch(*args):
                ans=lane(*args)
                votes.append(camera.f.anonymous(ans['tuned']))
                marks['first'+str(len(votes)-1)]=now()-shift
                return ans
            net.lane.one=watch
            optimized=arm.startswith('B')
            pending={}
            shift=now()+100*MS-min(m['host_rx_mono_ns'] for m in rows[begin])
            def submit(k):
                if k>=stop:return
                slot=buffers[k%4] if optimized else None
                pending[k]=[pool.submit(packet,data[k][j],m['host_rx_mono_ns']+shift,j,slot)
                    for j,(pool,m) in enumerate(zip((left,right),rows[k],strict=True))]
            for k in range(begin,begin+4):submit(k)
            for i in range(begin,stop):
                votes=[];marks={}
                got=[job.result() for job in pending.pop(i)]
                batch=[d[0] for d in got]
                wall={k+str(j):t-shift for j,(_,ts) in enumerate(got) for k,t in zip(('begin','decode','prepared'),ts)}
                marks['infer']=now()-shift
                feats=evaluate(net,batch,ring[i%4]) if optimized else net.eval(batch)
                marks['feature']=now()-shift
                decisions=[pol.process(im,*x) for (im,_),x in zip(batch,feats,strict=True)]
                torch.cuda.synchronize()
                views=[dict(camera=m['camera'],sha256=m['sha256'],first=votes[j],full=camera.f.anonymous(d),
                    fallback=bool(x[0]['fallback']),ego_valid=bool(ego['valid']))
                       for j,((_,m),x,(ego,d)) in enumerate(zip(batch,feats,decisions,strict=True))]
                done=now()-shift
                submit(i+4)
                row=dict(arm=arm,seq=i,due0=rows[i][0]['host_rx_mono_ns'],due1=rows[i][1]['host_rx_mono_ns'],
                    **wall,**marks,done=done,services=done-max(reference[i]['due']),shift=shift,crops=sum(len(x[-1]) for x in feats))
                for j,(item,ref) in enumerate(zip(views,reference[i]['views'],strict=True)):
                    require(item['camera']==ref['camera'] and item['sha256']==ref['sha256'],'swapped lens')
                    row.update({f'full{j}':hashed(decisions[j]),f'anon{j}':hashed(item),
                        f'ref{j}':int(hashed(item)==hashed(ref)),f'warn{j}':int(item['first']['alarm']),
                        f'alert{j}':int(item['full']['alarm'])})
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if i%100==0 or i in (begin,stop-1):
                    out.flush();print(arm,i,round(row['services']/MS,2),row['ref0'],row['ref1'],flush=True)
if __name__=='__main__':launch(Path(sys.argv[1]),*map(int,sys.argv[2:]))
