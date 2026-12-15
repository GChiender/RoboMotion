"""CPU-only timings with direct destination rows and one dedicated thread per additional band."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,itertools,os,time,json,sys,platform,csv
import numpy as np,cv2
from .stripe import resize
from .transport_bench import inputs,load,require,sha
from .transport import decode
now=time.monotonic_ns
CASES=(1933,1940,799)
SAMPLE=tuple(range(1,5301,41))
REPS=32

def patterns():
    y,x=np.indices((720,1280))
    yield 'grid',np.stack((x%256,y%256,(x+y)%256),2).astype('u1')
    yield 'checker',np.broadcast_to((((x+y)%2)*255)[:,:,None],(720,1280,3)).copy().astype('u1')
    z=np.zeros((720,1280,3),np.uint8)
    for j in (180,360,540):
        z[j-1]=[255,0,1]
        z[j]=[0,255,2]
    yield 'border',z
    yield 'noise',np.random.default_rng(6319).integers(0,256,(720,1280,3),dtype=np.uint8)
    yield 'white',np.full_like(z,255)
    yield 'black',np.zeros_like(z)

def images(indices,info):
    group={'sample':[(k,k,None) for k in indices]}
    blobs=load(group,info)
    for k in indices:
        for side in range(2):
            b,code=blobs[k,side]
            yield k,'video'+str(side*2),code,decode(b,code)

def run(out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(not cv2.ocl.useOpenCL() and not os.getenv('CUDA_VISIBLE_DEVICES') and os.sched_getaffinity(0)==set(range(8,12)),'CPU only')
    md=dict(cpu={k:int(Path(f'/sys/devices/system/cpu/cpu{k}/topology/core_id').read_text()) for k in range(8,12)},
        cv2=cv2.__version__,threads=cv2.getNumThreads(),numpy=np.__version__,python=platform.python_version(),
        start=time.time_ns(),load=os.getloadavg(),repeats=REPS,sha={p:sha(Path(__file__).with_name(p)) for p in ('stripe.py','stripe_run.py')})
    _,d,h,info,_=inputs()
    os.sched_setaffinity(0,{8})
    ids=iter([10,9,11])
    def pin():os.sched_setaffinity(0,{next(ids)})
    with ThreadPoolExecutor(max_workers=1,initializer=lambda:os.sched_setaffinity(0,{10})) as dual,ThreadPoolExecutor(
         max_workers=3,initializer=pin) as four,(out/'逐张.csv').open('x',encoding='utf-8-sig',newline='') as f:
        pool={1:None,2:dual,4:four}
        w=csv.writer(f)
        w.writerow(('phase','seq','side','digest','rank','arm','index','stripes','start','end','elapsed','different','out_sha'))
        warm=next(images((1933,),info))[-1]
        for _ in range(24):
            for n in pool:resize(warm,n,pool[n])
        def record(phase,z,rank,arm,order):
            seq,side,code,x=z
            results=[]
            for n in order:
                start=now()
                small=resize(x,n,pool[n])
                end=now()
                results.append((n,start,end,small))
            ref=next(r[-1] for r in results if r[0]==1)
            for i,(n,start,end,y) in enumerate(results):
                mismatch=np.count_nonzero(y!=ref)
                w.writerow((phase,seq,side,code,rank,arm,i,n,start,end,end-start,mismatch,hashlib.sha256(y).hexdigest()))
                require(not mismatch,'pixel drift')
        for label,x in patterns():
            record('pattern',(-1,label,hashlib.sha256(x).hexdigest(),x),0,0,(1,2,4))
        targets=list(images(CASES,info))
        for rank in range(REPS):
            for i,z in enumerate(targets):
                for arm in ((2,4) if (i+rank)%2==0 else (4,2)):
                    record('target',z,rank,arm,(1,arm,arm,1) if rank%2==0 else (arm,1,1,arm))
        print('targets',time.time_ns(),flush=True)
        for i,z in enumerate(images(SAMPLE,info)):
            for arm in ((2,4) if (i%2==0) else (4,2)):
                record('sample',z,0,arm,(1,arm,arm,1))
        print('sample',time.time_ns(),flush=True)
        permutations=list(itertools.permutations((1,2,4)))
        for a in range(0,5301,100):
            for seq,side,code,x in images(range(a,min(a+100,5301)),info):
                record('all',(seq,side,code,x),0,0,permutations[(2*seq+int(side[-1])//2)%6])
            f.flush()
            print(a,time.time_ns(),os.getloadavg()[0],flush=True)
    md.update(end=time.time_ns(),load_end=os.getloadavg())
    (out/'条件.json').write_text(json.dumps(md,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
