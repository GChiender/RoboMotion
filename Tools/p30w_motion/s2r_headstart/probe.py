from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,threading
from .probe_engine import trial,ref,build
from s2r_isolation.measure import observe
from s2r_split.pins import FRESH
from .source import block,inputs,WINDOWS, HERE,PRIOR,PIN,read,save,sha,require
from .order import ORDER
def run(dest):
    ref.camera.offline()
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and list(sorted(os.sched_getaffinity(0)))==[8,9,10,11],'scope')
    require(sha(PRIOR/'实测/整场.csv')==FRESH,'raw')
    dest.mkdir()
    old,events=inputs()
    hot=read(PRIOR/'处理/交接.csv')[8074:]
    require(len(hot)==8074 and len(old)==8082,'pairs')
    data=[ref.packed(x) for x in ref.camera.batches()[0]]
    require(len(data)==5301,'sources')
    nets,meta=zip(*(build() for _ in range(2)))
    ident=dict(source=FRESH,models=meta,manifest=ref.camera.f.MANIFEST,plan=sha(HERE/'probe.md'),
       code={k:sha(Path(__file__).with_name(k+'.py')) for k in ['probe_engine','source','flow','stripe','probe','order']})
    with (dest/'环境.json').open('x') as fp:json.dump(ident,fp,indent=2)
    samples=[];stop=threading.Event()
    monitor=threading.Thread(target=observe,args=(stop,samples),daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool, ThreadPoolExecutor(max_workers=1) as extra:
            for n,(j,parts) in enumerate(ORDER):
                on=1
                rows0,dues,clocks=block(old,events,j,on)
                ids=[int(x['seq']) for x in rows0]
                with ThreadPoolExecutor(max_workers=2) as units:
                    rows,origin=trial('overlap',dues,[data[i] for i in ids],nets,pool,units,ids,clocks,on,parts,extra)
                for i,r in enumerate(rows):r.update(parts=parts,index=i-8,origin=origin,load=0)
                save(dest/(('窗口%d'%n if j>=0 else '整场')+'.csv'),rows)
                print('sealed',n,j,parts,flush=True)
    finally:
        stop.set()
        monitor.join()
        if samples:save(dest/'资源.csv',samples)
if __name__=='__main__':run(Path(sys.argv[1]))
