"""Full frozen P30W dual RGB replay. Only local files and an in-process GPU are used."""
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
import json,os,sys,time
from s2r_rgb import fresh as f
from s2r_rgb.inputs import jsonl,write,lines,require,MS
from s2r_contact.rgb_play import record,check_arrivals
from s2r_contact.rgb_graph import make_op,recapture
from s2r_recheck.rgb_live import schedule

now=time.monotonic_ns


def source_faults(current,last,gap):
    reasons=[]
    if last is not None and current!=last+1:reasons.append('sequence')
    if last is not None and not 0<gap<=250*MS:reasons.append('capture_gap')
    return reasons


def offline():
    def deny(name,args):
        if name in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('offline')
    sys.addaudithook(deny)
    os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'


def batches():
    manifest=f.RAW/'原始文件.sha256'
    require(f.digest(manifest)==f.MANIFEST,'manifest')
    spec={n:v for v,n in [s.split('  ',1) for s in manifest.read_text().splitlines()]}
    streams=[]; hashes={}
    for camera in f.CAMS:
        stream=[]
        for segment in range(1,10):
            stem=f'./同步影像/{camera}/{segment:07d}'
            for ext in ('.mjpg','.jsonl'):
                key=stem+ext
                require(f.digest(f.SOURCE/key)==spec[key],'source hash')
                hashes[key]=spec[key]
            end=0
            for i,r in enumerate(jsonl(f.SOURCE/(stem+'.jsonl'))):
                require(r['offset_bytes']==end and r['jpeg_markers'] and r['epoch']==1 and r['v4l2_flags']==73729
                     and r['v4l2_mono_ns']+r['clock_offset_ns']==r['board_unix_ns'],'metadata')
                end+=r['length_bytes']
                prev=stream[-1] if stream else None
                stream.append(dict(camera=camera,segment=segment,idx=i,boot_id=r['boot_id'],
                        sequence=r['sequence'],offset_bytes=r['offset_bytes'],length_bytes=r['length_bytes'],
                        board_ns=r['board_unix_ns'],v4l2_mono_ns=r['v4l2_mono_ns'],pts=r['v4l2_mono_ns']/1e9,
                        host_rx_mono_ns=r['host_rx_mono_ns'],dequeue_ns=r['board_dequeue_mono_ns']-r['v4l2_mono_ns'],
                        delta_ns=r['clock_uncertainty_ns'],faults=source_faults(r['sequence'],
                             prev['sequence'] if prev else None,r['v4l2_mono_ns']-prev['v4l2_mono_ns'] if prev else None)))
            require(end==(f.SOURCE/(stem+'.mjpg')).stat().st_size,'unexpected bytes')
        require([r['sequence'] for r in stream]==list(range(5301)),'frame count')
        streams.append(stream)
    pairs=list(zip(*streams,strict=True))
    for pair in pairs:f.check_pair(*pair)
    require(len({v['boot_id'] for p in pairs for v in p})==1,'boot')
    return pairs,hashes


def setup(vision):
    f.verified()
    sys.path.insert(0,str(f.V))
    import policy10
    from source import read
    from overlap9 import overlap,build,cv2,torch
    torch.set_num_threads(1);cv2.setNumThreads(1)
    old=jsonl(vision/'交付复核01/old.jsonl')[:8]
    warm=[[read(v['camera'],v['segment'],v['idx']) for v in b['views']] for b in old]
    require(all(x[1]['sha256']==v['sha256'] for p,b in zip(warm,old) for x,v in zip(p,b['views'])),'warm')
    net=overlap(build(),warm[:2])
    op=make_op();audit=[]
    for module in (net.main,net.aux):
        (module.graph,module.out,module.mod),meta=recapture(module,op)
        audit.append(meta)
    return net,warm,dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cv=cv2.__version__,
            graphs=audit,sizes=net.dense.sizes,transform_min=net.dense.model.transform.min_size,
            transform_max=net.dense.model.transform.max_size,frozen=f.LOCK,
            clock=str(time.get_clock_info('monotonic')),warmup=record(old))


def replay(net,warm,pairs,out):
    from policy10 import Patrol10
    import torch
    net.fresh();policy=Patrol10()
    for pair in warm:
        for (im,_),x in zip(pair,net.eval(pair),strict=True):policy.process(im,*x)
    torch.cuda.synchronize()
    net.fresh();policy=Patrol10()
    fn=net.lane.one
    def watch(*args,**kw):
        result=fn(*args,**kw)
        cues.append(f.anonymous(result['tuned']))
        marks.append(now()-shift)
        return result
    net.lane.one=watch
    rx=[[r['host_rx_mono_ns'] for r in pair] for pair in pairs]
    base=now()+200*MS
    origin=min(min(p) for p in rx)
    shift=base-origin
    jobs=schedule(rx,base)
    inbox=SimpleQueue();decoded=SimpleQueue()
    def deliver():
        for target,i,j in jobs:
            while (remain:=target-now())>0:time.sleep(remain/1e9)
            inbox.put((i,j,now()-shift))
    def worker():
        try:
            for _ in jobs:
                i,j,arrival=inbox.get()
                begin=now()-shift
                image=f.decode([pairs[i][j]])[0]
                decoded.put((i,j,arrival,begin,now()-shift,image))
        except Exception as exc:decoded.put(exc)
    sender=Thread(target=deliver,daemon=True);decoder=Thread(target=worker,daemon=True)
    sender.start();decoder.start()
    pending={}
    last=0
    print('start',len(pairs),time.time_ns(),os.getloadavg(),flush=True)
    with out.open('x') as fp:
        for i,pair in enumerate(pairs):
            while len(pending.get(i,{}))<2:
                item=decoded.get()
                if isinstance(item,Exception):raise item
                pending.setdefault(item[0],{})[item[1]]=item
            arrival,begin,end,images=map(list,zip(*(pending[i][j][2:] for j in range(2))))
            del pending[i]
            marks=[];cues=[];results=[];complete=[]
            infer=now()-shift
            features=net.eval(images)
            for (im,_),x in zip(images,features,strict=True):
                results.append(policy.process(im,*x))
                complete.append(now()-shift)
            torch.cuda.synchronize()
            views=[dict(camera=m['camera'],sha256=m['sha256'],first=cues[j],full=f.anonymous(d),
                      fallback=bool(x[0]['fallback']),ego_valid=bool(ego['valid']))
                   for j,((_,m),x,(ego,d)) in enumerate(zip(images,features,results,strict=True))]
            done=now()-shift
            check_arrivals(rx[i],arrival,begin,end,infer,marks,complete,done)
            require(last<infer and all(not y['first']['alarm'] or y['full']['alarm'] for y in views),'output')
            last=done
            row=dict(seq=pair[0]['sequence'],shift=shift,due=rx[i],arr=arrival,begin=begin,end=end,
                     infer=infer,first=marks,complete=complete,done=done,views=views)
            fp.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            fp.flush()
            if i%300==0:print(i,pair[0]['sequence'],time.time_ns(),(done-infer)/MS,(done-max(rx[i]))/MS,flush=True)
    sender.join();decoder.join()
    require(not pending and decoded.empty() and inbox.empty(),'incomplete')
    print('end',time.time_ns(),os.getloadavg(),f.digest(out),flush=True)


def run(out):
    offline()
    pairs,hashes=batches()
    net,warm,metadata=setup(out.parent)
    out.mkdir()
    write(out/'setup.json',dict(**metadata,files=hashes,manifest=f.MANIFEST,code=f.digest(Path(__file__))))
    replay(net,warm,pairs,out/'gpu.jsonl')


if __name__=='__main__':run(Path(sys.argv[1]))
