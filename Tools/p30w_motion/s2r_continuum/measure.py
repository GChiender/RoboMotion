from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,threading
from .engine import trial,ref,build
from s2r_isolation.measure import observe
from s2r_headstart.pins import FRESH
from s2r_headstart.source import inputs,block
from .core import HERE,PARENT,PIN,read,save,sha,require
NARROW=(8,9,10,11)
WIDE=(8,10,12,14)
SERIES=[(NARROW,0),(WIDE,0),(WIDE,1),(WIDE,1),(WIDE,0),(NARROW,0),(WIDE,1)]

def setmask(mask):
    for thread in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(thread.name),mask)
        except ProcessLookupError:pass
    require(sorted(os.sched_getaffinity(0))==list(mask),'affinity')
    return ','.join(map(str,mask))
def run(dest):
    ref.camera.offline()
    require(sha(PARENT.parent/'SHA256SUMS')==PIN and sorted(os.sched_getaffinity(0))==list(WIDE),'scope')
    require(sha(PARENT/'实测/整场.csv')==FRESH,'raw')
    dest.mkdir()
    old,events=inputs()
    data=[ref.packed(x) for x in ref.camera.batches()[0]]
    require(len(data)==5301,'sources')
    nets,meta=zip(*(build() for _ in range(2)))
    ident=dict(source=FRESH,models=meta,manifest=ref.camera.f.MANIFEST,plan=sha(HERE/'plan.md'),
       code={k:sha(Path(__file__).with_name(k+'.py')) for k in ['engine','core','pipeline','measure']},
       physical={str(i):int(Path('/sys/devices/system/cpu/cpu%d/topology/core_id'%i).read_text()) for i in set(WIDE+NARROW)})
    with (dest/'环境.json').open('x') as fp:json.dump(ident,fp,indent=2)
    samples=[];stop=threading.Event()
    monitor=threading.Thread(target=observe,args=(stop,samples),daemon=True)
    monitor.start()
    try:
        for n,(mask,parallel) in enumerate(SERIES):
            label=setmask(mask)
            j=7682 if n<6 else -8
            rows0,dues,clocks=block(old,events,j,1)
            ids=[int(x['seq']) for x in rows0]
            with ThreadPoolExecutor(max_workers=4) as pool,ThreadPoolExecutor(max_workers=2) as units:
                rows,origin=trial('overlap',dues,[data[i] for i in ids],nets,pool,units,ids,clocks,1,parallel)
            for i,r in enumerate(rows):r.update(index=i-8,origin=origin,load=0,affinity=label)
            save(dest/(('窗口%d'%n if j>=0 else '整场')+'.csv'),rows)
            print('sealed',n,j,parallel,label,flush=True)
    finally:
        stop.set()
        monitor.join()
        if samples:save(dest/'资源.csv',samples)
if __name__=='__main__':run(Path(sys.argv[1]))
