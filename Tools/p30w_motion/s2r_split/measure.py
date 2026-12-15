from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,threading
from .engine import trial,ref,build
from s2r_isolation.measure import observe
from s2r_isolation.pins import FRESH
from .guard import HERE,PRIOR,PIN,read,save,sha,require
def run(dest):
    ref.camera.offline()
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and list(sorted(os.sched_getaffinity(0)))==[8,9,10,11],'scope')
    require(sha(PRIOR/'实测/整场.csv')==FRESH,'raw')
    dest.mkdir()
    old=read(PRIOR/'实测/整场.csv')
    hot=read(PRIOR/'处理/交接.csv')[8074:]
    require(len(hot)==8074 and len(old)==8082,'pairs')
    data=[ref.packed(x) for x in ref.camera.batches()[0]]
    require(len(data)==5301,'sources')
    nets,meta=zip(*(build() for _ in range(2)))
    ident=dict(source=FRESH,models=meta,manifest=ref.camera.f.MANIFEST,plan=sha(HERE/'plan.md'),
       code={k:sha(Path(__file__).with_name(k+'.py')) for k in ['engine','guard','measure']})
    with (dest/'环境.json').open('x') as fp:json.dump(ident,fp,indent=2)
    samples=[];stop=threading.Event()
    monitor=threading.Thread(target=observe,args=(stop,samples),daemon=True)
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n,(j,on) in enumerate([(2576,False),(2576,True),(7682,True),(7682,False),(-8,True)]):
                block=old[j+8:j+400] if j>=0 else old
                ages=[int(x['rx_ns'])-int(x['previous_ns']) for x in hot[j:j+392]] if j>=0 else [0]*8+[int(x['rx_ns'])-int(x['previous_ns']) for x in hot]
                ids=[int(x['seq']) for x in block]
                dues=[int(x['due_ns'])-int(block[8]['due_ns']) for x in block]
                require(len(block)==len(ages)==(392 if j>=0 else 8082),'length')
                with ThreadPoolExecutor(max_workers=2) as units:
                    rows,origin=trial('overlap',dues,[data[i] for i in ids],nets,pool,units,ids,ages,on)
                for i,r in enumerate(rows):r.update(index=i-8,origin=origin,load=0)
                save(dest/(('窗口%d'%n if j>=0 else '整场')+'.csv'),rows)
                print('sealed',n,j,on,flush=True)
    finally:
        stop.set()
        monitor.join()
        if samples:save(dest/'资源.csv',samples)
if __name__=='__main__':run(Path(sys.argv[1]))
