"""Causal deadline selection of complete pairs. No transport, robot API or image export."""
from pathlib import Path
from queue import SimpleQueue
from threading import Thread,Condition
import os
import time
import sys
from s2r_rgb import fresh as f
from s2r_rgb.inputs import require, jsonl, sha, write, lines, MS
from s2r_recheck.rgb_live import schedule,CLOCK

VISION = f.LAB/'P30W_仿真训练'/f.TAG/'视觉'
CLOCKS = VISION/'交付复核01/current_clocks.jsonl'
ARMS = ('fifo_clean','latest_clean','latest_pause','fifo_pause')
PAUSES = (400,12000,24000,36000,48000)
RESERVE = 80*MS
now = time.monotonic_ns


def choose(policy, pending, tick):
    """(index, complete, absolute expiry) monotonically ordered by pair index."""
    require(policy in ('fifo','latest'),'policy')
    ready = [r for r in pending if r[1]<=tick]
    if not ready:return None,[]
    if policy=='fifo':return ready[0][0],[]
    newest,_,deadline = ready[-1]
    skipped = [(i,'replaced') for i,_,_ in ready[:-1]]
    if tick+RESERVE>deadline:
        return None,skipped+[(newest,'expired' if tick>deadline else 'budget')]
    return newest,skipped


def next_open(t,origin,mode):
    if mode=='pause':
        for p in PAUSES:
            start = origin+p*MS
            if start<=t<start+500*MS:return start+500*MS
    return t


def clocks():
    require(sha(CLOCKS)==CLOCK,'causal clock')
    v=jsonl(CLOCKS)
    require(len(v)==1152,'count')
    return list(zip(v[::2],v[1::2],strict=True))


def deadline(pair):
    return min(v['raw_estimate_ns'] for v in pair)+250*MS-max(v['clock_uncertainty_ns'] for v in pair)


def run_arm(arm, net, warm, pairs, anchors, out):
    from policy10 import Patrol10
    import torch
    policy,mode = arm.split('_')
    net.fresh()
    head=Patrol10()
    for p in warm:
        for (im,_),x in zip(p,net.eval(p),strict=True):head.process(im,*x)
    torch.cuda.synchronize()
    net.fresh()
    head=Patrol10()
    rx=[[v['host_rx_mono_ns'] for v in p] for p in pairs]
    rows=[dict(batch=i,sequence=i+4473,rx=times,put=[None,None],start=[None,None],end=[None,None],
               digest=[None,None],expiry=deadline(a)) for i,(times,a) in enumerate(zip(rx,anchors,strict=True))]
    origin=min(min(a) for a in rx)
    base=now()+200*MS
    shift=base-origin
    jobs=schedule(rx,base)
    inbox=SimpleQueue()
    wake=Condition()
    available={}
    fail=[]
    def clock():return now()-shift
    def producer():
        for target,i,j in jobs:
            while (wait:=target-now())>0:time.sleep(wait/1e9)
            inbox.put((i,j,clock()))
    def decoder():
        try:
            for _ in jobs:
                i,j,t=inbox.get()
                r=rows[i]
                r['put'][j]=t
                r['start'][j]=clock()
                frame=f.decode([pairs[i][j]])[0]
                r['digest'][j]=frame[1]['sha256']
                r['end'][j]=clock()
                with wake:
                    slot=available.setdefault(i,{})
                    slot[j]=frame
                    if len(slot)==2:
                        r['complete']=clock()
                        wake.notify()
        except BaseException as exc:
            with wake:
                fail.append(exc)
                wake.notify()
    workers=[Thread(target=fn,daemon=True) for fn in [producer,decoder]]
    for worker in workers:worker.start()
    cursor=0
    previous=-1
    print(arm,'start',os.getloadavg(),flush=True)
    while cursor<len(rows):
        with wake:
            while cursor not in available or len(available[cursor])!=2:
                if fail:raise fail[0]
                wake.wait()
            tick=clock()
            free=next_open(tick,origin,mode)
            if free>tick:
                wake.wait((free-tick)/1e9)
                continue
            pending=[]
            for i in range(cursor,len(rows)):
                if i not in available or len(available[i])!=2:break
                pending.append((i,rows[i]['complete'],rows[i]['expiry']))
            k,skips=choose(policy,pending,tick)
            for i,reason in skips:
                require(cursor==i,'order')
                del available[i]
                rows[i].update(dispatch=tick,action=reason)
                cursor+=1
            if k is None:continue
            require(k==cursor,'queue')
            cursor+=1
            images=available.pop(k)
            batch=[images[0],images[1]]
        reset=k!=previous+1
        if reset:
            net.fresh()
            head=Patrol10()
        previous=k
        start=clock()
        obs=net.eval(batch)
        pred=[head.process(im,*x) for (im,_),x in zip(batch,obs,strict=True)]
        torch.cuda.synchronize()
        full=[dict(fallback=bool(v[0]['fallback']),ego_valid=bool(ego['valid']),**f.anonymous(y))
              for v,(ego,y) in zip(obs,pred,strict=True)]
        rows[k].update(dispatch=tick,action='infer',reset=reset,infer=start,full=full,done=clock())
    for worker in workers:worker.join()
    require(not available and not fail and inbox.empty(),'unfinished')
    lines(out/(arm+'.jsonl'),rows)
    print(arm,'end',os.getloadavg(),'inferred',sum(r['action']=='infer' for r in rows),flush=True)


def gpu(out):
    def offline(name,args):
        if name in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline only')
    sys.addaudithook(offline)
    require(len(os.sched_getaffinity(0))<=4,'cores')
    pairs,files=f.verified()
    anchors=clocks()
    sys.path.insert(0,str(f.V))
    import policy10
    from overlap9 import overlap, build, torch, cv2
    from source import read
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    old=jsonl(VISION/'交付复核01/old.jsonl')[:8]
    warm=[[read(v['camera'],v['segment'],v['idx']) for v in b['views']] for b in old]
    require(all(x[1]['sha256']==v['sha256'] for p,b in zip(warm,old) for x,v in zip(p,b['views'])),'warmup')
    net=overlap(build(),warm[:2])
    out.mkdir(exist_ok=False)
    write(out/'index.json',dict(gpu=torch.cuda.get_device_name(),cv=cv2.__version__,torch=torch.__version__,
                               source=files,code=sha(Path(__file__)),V10=f.LOCK,clocks=CLOCK,
                               cpus=sorted(os.sched_getaffinity(0)),warmup=[v[1]['sha256'] for p in warm for v in p],
                               reserve_ns=RESERVE,pauses=PAUSES,arms=ARMS))
    for arm in ARMS:run_arm(arm,net,warm,pairs,anchors,out)


if __name__=='__main__':gpu(Path(sys.argv[1]))
