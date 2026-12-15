"""Replay only local JPEG archives, retaining wall scheduling delays. No robot I/O."""
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
import time,sys,os
from s2r_rgb import fresh
from s2r_rgb.inputs import MS,sha,require,lines,write,jsonl
from .rgb_delivery import identity,FIELDS

now=time.monotonic_ns
CURRENT='0fd6b635dc852d3fecdce85770d2fbc861c9fdc29cfb6a30c5d1ba00206ea530'
CLOCK='eeb7bf3a5b765f71eb27ac138f3b4f7f7306906e5a384a15f599c1128f5fdef9'
REF='69cad9401d16a60cd39b2cd1481c7cf0725e80053ed068aab2d6dd6f7dfb0eca'


def schedule(rx,base):
    require(rx and all(len(pair)==2 for pair in rx),'missing pair')
    shift=base-min(min(pair) for pair in rx)
    return sorted((t+shift,k,j) for k,pair in enumerate(rx) for j,t in enumerate(pair))


def validate(mode,due,arr,start,end,infer,early,done,prev):
    require(mode in ('async','serial') and all(a<=b<=c<d<=infer for a,b,c,d in
            zip(due,arr,start,end,strict=True)) and prev<=infer<=early<=done,'causality')
    if mode=='serial':require(min(start)>=max(prev,max(arr)),'barrier')


def run(root,out):
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline')
    sys.addaudithook(offline)
    os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
    pairs,files=fresh.verified()
    src=root/'交付复核01'
    expected=src/'current.jsonl'
    ref=root/'实录巡检01/本场检测/frames.jsonl'
    require(sha(expected)==CURRENT and sha(ref)==REF and sha(src/'current_clocks.jsonl')==CLOCK,'changed input')
    profiles=jsonl(expected)
    orig=jsonl(ref)
    rx=[[v['host_rx_mono_ns'] for v in p] for p in pairs]
    require(rx==[r['rx'] for r in profiles],'archive time')
    sys.path.insert(0,str(fresh.V))
    from policy10 import Patrol10
    from overlap9 import overlap,build,cv2,torch
    from source import read
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    old=jsonl(src/'old.jsonl')[:8]
    warm=[[read(v['camera'],v['segment'],v['idx']) for v in b['views']] for b in old]
    require(all(identity(frame[1],v) for p,b in zip(warm,old) for frame,v in zip(p,b['views'])),'warmup')
    net=overlap(build(),warm[:2])
    out.mkdir(parents=True,exist_ok=False)
    write(out/'run.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cv=cv2.__version__,
          timer=str(time.get_clock_info('monotonic')),frozen=fresh.LOCK,files=files,source_npz=fresh.NPZ,
          code=sha(Path(__file__)),profile=CURRENT,clock=CLOCK,ref=REF,
          warmup=[[v['sha256'] for v in b['views']] for b in old]))
    for mode in ('async','serial'):
        net.fresh()
        policy=Patrol10()
        for pair in warm:
            obs=net.eval(pair)
            for (im,_),z in zip(pair,obs):policy.process(im,*z)
        torch.cuda.synchronize()
        net.fresh()
        policy=Patrol10()
        observe=net.lane.one
        def tap(*args,**kw):
            result=observe(*args,**kw)
            hints.append(fresh.anonymous(result['tuned']))
            if len(hints)==2:
                published.append((tuple(hints),now()))
            return result
        net.lane.one=tap
        queue=SimpleQueue()
        decoded=SimpleQueue()
        origin=min(min(x) for x in rx)
        base=now()+200*MS
        jobs=schedule(rx,base)
        def launch():
            for due,k,j in jobs:
                while (wait:=due-now())>0:time.sleep(wait/1e9)
                queue.put((k,j,now()))
        def decode(k,j,stamp):
            start=now()
            frame=fresh.decode([pairs[k][j]])[0]
            return k,j,stamp,start,now(),frame
        def worker():
            try:
                for _ in jobs:decoded.put(decode(*queue.get()))
            except Exception as exc:decoded.put(exc)
        sender=Thread(target=launch,daemon=True)
        sender.start()
        if mode=='async':
            thread=Thread(target=worker,daemon=True)
            thread.start()
        print(mode,'start',time.time_ns(),os.getloadavg(),flush=True)
        pending={}
        results=[]
        prev=0
        for k in range(len(pairs)):
            while len(pending.get(k,{}))<2:
                item=(decoded if mode=='async' else queue).get()
                if isinstance(item,Exception):raise item
                pending.setdefault(item[0],{})[item[1]]=item
            items=pending.pop(k)
            if mode=='serial':items={j:decode(*item) for j,item in items.items()}
            arr,begin,end,images=map(list,zip(*(items[j][2:] for j in (0,1))))
            hints=[];published=[]
            infer=now()
            features=net.eval(images)
            preds=[policy.process(im,*x) for (im,_),x in zip(images,features,strict=True)]
            torch.cuda.synchronize()
            final=[dict(fallback=bool(obs[0]['fallback']),ego_valid=bool(ego['valid']),**fresh.anonymous(full))
                   for obs,(ego,full) in zip(features,preds,strict=True)]
            done=now()
            [(heads,early)]=published
            due=[base+t-origin for t in rx[k]]
            validate(mode,due,arr,begin,end,infer,early,done,prev)
            prev=done
            views=[]
            for j,(_,meta) in enumerate(images):
                v=profiles[k]['views'][j]
                truth=orig[2*k+j]
                require(identity(v,meta) and identity(meta,truth),'SHA or identity')
                exact=heads[j]==v['first'] and final[j]=={q:truth[q] for q in final[j]}
                views.append(dict(**{q:meta[q] for q in FIELDS},first=heads[j],full=final[j],exact=exact))
            results.append(dict(batch=k,base=base,origin=origin,due=due,arr=arr,begin=begin,end=end,
                                infer=infer,early=early,done=done,views=views))
            if k%150==0:print(mode,k,(done-max(due))/MS,flush=True)
        sender.join()
        if mode=='async':thread.join()
        require(not pending and queue.empty() and decoded.empty(),'pending')
        lines(out/(mode+'.jsonl'),results)
        print(mode,'end',time.time_ns(),os.getloadavg(),'diff',sum(not v['exact'] for b in results for v in b['views']),flush=True)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
