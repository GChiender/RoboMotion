"""Wall-clock causal replay, one decode per image, a frozen V10 control and an equivalent graph."""
import hashlib,json,os,sys,time
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from s2r_rgb import fresh
from s2r_rgb.inputs import sha,require,lines,write,jsonl
from s2r_recheck.rgb_delivery import FIELDS,identity
from s2r_recheck.rgb_live import schedule,validate,CLOCK,CURRENT,REF
from .rgb_graph import make_op,recapture

now=time.monotonic_ns
ORDER=('original1','fused1','fused2','original2')


def record(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def check_arrivals(due,arr,start,end,infer,heads,complete,done):
    require(all(len(x)==2 for x in (heads,complete,arr,due,start,end)),'two frames')
    validate('async',due,arr,start,end,infer,heads[1],done,0)
    require(infer<=heads[0]<=heads[1]<=complete[0]<=complete[1]<=done,'order')


def measure(pairs,rx,profiles,truth,net,warm,tag):
    from policy10 import Patrol10
    import torch
    net.fresh()
    policy=Patrol10()
    for pair in warm:
        for (im,_),x in zip(pair,net.eval(pair),strict=True):policy.process(im,*x)
    torch.cuda.synchronize()
    net.fresh()
    policy=Patrol10()
    first=net.lane.one
    def observe(*args,**kw):
        result=first(*args,**kw)
        heads.append(fresh.anonymous(result['tuned']))
        first_times.append(now())
        return result
    net.lane.one=observe
    inbox=SimpleQueue()
    decoded=SimpleQueue()
    base=now()+200000000
    origin=min(min(p) for p in rx)
    jobs=schedule(rx,base)
    def deliver():
        for due,k,j in jobs:
            while (gap:=due-now())>0:time.sleep(gap*1e-9)
            inbox.put((k,j,now()))
    def worker():
        try:
            for _ in jobs:
                k,j,arr=inbox.get()
                begin=now()
                image=fresh.decode([pairs[k][j]])[0]
                require(identity(profiles[k]['views'][j],image[1]),'wrong frame')
                decoded.put((k,j,arr,begin,now(),image))
        except Exception as e:decoded.put(e)
    prod=Thread(target=deliver,daemon=True)
    cpu=Thread(target=worker,daemon=True)
    cpu.start();prod.start()
    pending={}
    rows=[]
    prev=0
    print(tag,'begin',time.time_ns(),os.getloadavg(),flush=True)
    for k in range(len(pairs)):
        while len(pending.get(k,{}))<2:
            item=decoded.get()
            if isinstance(item,Exception):raise item
            pending.setdefault(item[0],{})[item[1]]=item
        pack=pending.pop(k)
        arr,begin,end,images=map(list,zip(*(pack[j][2:] for j in range(2))))
        heads=[];first_times=[];pred=[];complete=[]
        infer=now()
        features=net.eval(images)
        policy_start=now()
        for (im,_),x in zip(images,features,strict=True):
            pred.append(policy.process(im,*x))
            complete.append(now())
        torch.cuda.synchronize()
        full=[dict(fallback=bool(obs[0]['fallback']),ego_valid=bool(ego['valid']),**fresh.anonymous(q))
              for obs,(ego,q) in zip(features,pred,strict=True)]
        done=now()
        due=[base+t-origin for t in rx[k]]
        check_arrivals(due,arr,begin,end,infer,first_times,complete,done)
        require(prev<=infer,'consumer order')
        prev=done
        views=[]
        for j,(_,meta) in enumerate(images):
            ref=truth[2*k+j]
            require(identity(meta,ref),'reference')
            exact=heads[j]==profiles[k]['views'][j]['first'] and full[j]=={s:ref[s] for s in full[j]}
            views.append(dict(**{q:meta[q] for q in FIELDS},first=heads[j],full=full[j],exact=exact,
                              features_sha256=record(features[j]),detail_sha256=record(pred[j])))
        rows.append(dict(batch=k,base=base,origin=origin,due=due,arr=arr,begin=begin,end=end,infer=infer,
                    first_times=first_times,early=first_times[-1],policy_start=policy_start,complete=complete,
                    done=done,views=views,seats=sum(len(x[-1]) for x in features)))
        if k%192==0:print(tag,k,'ms',(done-max(due))*1e-6,flush=True)
    prod.join();cpu.join()
    require(not pending and inbox.empty() and decoded.empty(),'incomplete')
    print(tag,'end',time.time_ns(),os.getloadavg(),sum(not v['exact'] for r in rows for v in r['views']),flush=True)
    return rows


def run(parent,out,history_check=None):
    def deny(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('offline')
    sys.addaudithook(deny)
    os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
    pairs,files=fresh.verified()
    src=parent/'交付复核01'
    ref=parent/'实录巡检01/本场检测/frames.jsonl'
    expected=src/'current.jsonl'
    require(sha(expected)==CURRENT and sha(ref)==REF and sha(src/'current_clocks.jsonl')==CLOCK,'reference SHA')
    profiles=jsonl(expected)
    truth=jsonl(ref)
    rx=[[v['host_rx_mono_ns'] for v in p] for p in pairs]
    require(rx==[r['rx'] for r in profiles],'rx mismatch')
    sys.path.insert(0,str(fresh.V))
    import policy10
    from source import read
    from overlap9 import overlap,build,cv2,torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    old=jsonl(src/'old.jsonl')[:8]
    warm=[[read(v['camera'],v['segment'],v['idx']) for v in b['views']] for b in old]
    require(all(identity(frame[1],v) for p,b in zip(warm,old) for frame,v in zip(p,b['views'])),'warm-up')
    net=overlap(build(),warm[:2])
    mods=[net.main,net.aux]
    original=[(m.graph,m.out,m.mod) for m in mods]
    op=make_op()
    pairs_meta=[recapture(m,op) for m in mods]
    optimized=[q[0] for q in pairs_meta]
    roi=net.dense.model.roi_heads
    out.mkdir(parents=True,exist_ok=False)
    write(out/'setup.json',dict(order=ORDER,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
         cv=cv2.__version__,clock=str(time.get_clock_info('monotonic')),files=files,frozen=fresh.LOCK,
         npz=fresh.NPZ,profile=CURRENT,ref=REF,telemetry=CLOCK,warmup=record(old),has_mask=roi.has_mask(),
         graphs=[q[1] for q in pairs_meta],scripts={f.name:sha(f) for f in
         [Path(__file__).with_name('rgb_'+k+'.py') for k in ('kernel','graph','play')]}))
    history=None
    for tag in ORDER:
        use=tag.startswith('fused')
        for m,(graph,out_tensors,_) in zip(mods,optimized if use else original):
            m.graph=graph;m.out=out_tensors
        result=measure(pairs,rx,profiles,truth,net,warm,tag)
        lines(out/(tag+'.jsonl'),result)
        current=[(v['features_sha256'],v['detail_sha256']) for r in result for v in r['views']]
        if history is None:history=current
        print(tag,'detail mismatch',sum(a!=b for a,b in zip(history,current,strict=True)),flush=True)

    if history_check is not None:
        for m,(graph,outputs,_) in zip(mods,optimized):m.graph=graph;m.out=outputs
        from .rgb_history import compare_old
        compare_old(net,out,src)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
