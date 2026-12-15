"""Same input timing, baseline crop schedule, frozen models. Save details after the timed region."""
from pathlib import Path
import sys,os,json,threading,gzip
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from .history import observe
from s2r_continuum import long_engine as engine
from s2r_continuum.long_measure import WIDE,setmask,model_inputs
from s2r_continuum.core import HERE as PRIOR,sha,require,save
from s2r_isolation.measure import observe as monitor

HERE=PRIOR.parents[1]/'task_p30w_s2r_sameworld/history'
OLD=PRIOR/'长测'
PIN='bf766c289743d2a8bea48d62dfde3c7e1a4ddb6c97b6963939eea788e8496c27'
INPUT='97c6359456e24a02d4da4d4ffa287d0440a4201e6f494c1b26fe6cb864c67cc4'
REC='ee34fcc98dd15b096dcac8755d0ea2036eb11803f43ea2ff5cd6e83a45c1b299'

def run(dest):
    engine.ref.camera.offline()
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and sorted(os.sched_getaffinity(0))==list(WIDE),'setup')
    require(sha(OLD/'输入.csv')==INPUT and sha(OLD/'整场.csv')==REC,'source')
    dues,clocks,ids=model_inputs(OLD/'输入.csv')
    data=[engine.ref.packed(x) for x in engine.ref.camera.batches()[0]]
    require(len(data)==5301 and len(ids)==13464,'sources')
    dest.mkdir()
    nets,meta=zip(*(engine.build() for _ in range(2)))
    mapping={tag:sha(Path(__file__).with_name(tag+'.py')) for tag in ('history','history_measure')}
    for tag in ['long_engine','long_measure','long_source']:
        mapping[tag]=sha(Path(engine.__file__).with_name(tag+'.py'))
    desc=dict(prior=PIN,input_sha=INPUT,base=REC,code=mapping,models=meta,manifest=engine.ref.camera.f.MANIFEST,
        plan=sha(HERE/'plan.md'),parallel=0,physical={str(i):int(Path('/sys/devices/system/cpu/cpu%d/topology/core_id'%i).read_text()) for i in WIDE})
    with (dest/'环境.json').open('x') as out: json.dump(desc,out,indent=2)
    samples=[];stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stop,samples),daemon=True)
    watcher.start()
    try:
        label=setmask(WIDE)
        raw={}
        with ThreadPoolExecutor(max_workers=4) as pool,ThreadPoolExecutor(max_workers=2) as units,patch.object(
                engine,'digest',lambda item:observe(item,raw)):
            rows,origin=engine.trial('overlap',dues,[data[i] for i in ids],nets,pool,units,ids,clocks,1,0)
        for i,r in enumerate(rows):r.update(index=i-8,origin=origin,load=0,affinity=label)
        save(dest/'整场.csv',rows)
        require(set(raw)=={r[k] for r in rows for k in ('detail0','detail2')},'missing detail')
        with gzip.open(dest/'内部.jsonl.gz','xt',encoding='utf-8',compresslevel=4) as out:
            for key,value in sorted(raw.items()): out.write(value+'\n')
        print('sealed',len(rows),len(raw),flush=True)
    finally:
        stop.set()
        watcher.join()
        if samples:save(dest/'资源.csv',samples)
if __name__=='__main__':run(Path(sys.argv[1]))
