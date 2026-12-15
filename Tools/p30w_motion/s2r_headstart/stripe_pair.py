"""Queue-aware control, using the same CPU mask and driver worker limit without explicit thread pinning."""
from concurrent.futures import ThreadPoolExecutor
import sys,os,csv,hashlib
from pathlib import Path
from .stripe_run import resize,inputs,images,CASES,now,require,cv2

def work(inputs,drivers,n,helpers):
    if len(inputs) not in (1,2) or helpers is drivers:raise ValueError('separate helper pool required')
    start=now()
    futures=[drivers.submit(resize,x,n,helpers) for x in inputs]
    y=[f.result(timeout=3) for f in futures]
    return now()-start,y

def run(folder):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(not cv2.ocl.useOpenCL() and not os.getenv('CUDA_VISIBLE_DEVICES') and os.sched_getaffinity(0)==set(range(8,12)),'CPU only')
    info=inputs()[3]
    z=list(images(CASES,info))
    with ThreadPoolExecutor(4) as drivers,ThreadPoolExecutor(1) as small,ThreadPoolExecutor(3) as helpers,(
         folder/'并发.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        out=csv.writer(fp)
        out.writerow(('seq','mode','rank','arm','index','stripes','elapsed','out0','out2'))
        pools={1:None,2:small,4:helpers}
        for rank in range(-4,24):
            for i,k in enumerate(CASES):
                for mode,size in (('later',1),('sync',2)):
                    data=[q[-1] for q in z[2*i:2*i+size]]
                    for arm in ((2,4) if rank%2==0 else (4,2)):
                        run=(1,arm,arm,1) if rank%2==0 else (arm,1,1,arm)
                        batch=[work(data,drivers,n,pools[n]) for n in run]
                        if rank<0:continue
                        for j,(cost,x) in enumerate(batch):
                            hashes=[hashlib.sha256(v).hexdigest() for v in x]
                            out.writerow((k,mode,rank,arm,j,run[j],cost,hashes[0],hashes[1] if size==2 else ''))
if __name__=='__main__':run(Path(sys.argv[1]))
