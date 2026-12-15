"""Audit completed independent runs in parallel. Publish only after the entire signed roster agrees."""
from pathlib import Path
import time,sys,tempfile,csv
from concurrent.futures import ProcessPoolExecutor
from . import batch,trial,held,check
from .trial import load,sha,save,require,study,read
NAMES=('任务','签收','点检','时序','入区','回零')

def audit(args):
    dst,work=args
    result=check.one(work)
    dst.mkdir()
    for name,rows in zip(NAMES,result,strict=True):
        if rows:save(dst,name,rows)

def merge(d,n,out):
    out.mkdir()
    for name in NAMES:
        with_header=None
        for i in range(n):
            f=d/str(i)/(name+'.csv')
            if not f.exists():continue
            with f.open(encoding='utf-8-sig',newline='') as src:
                header=src.readline()
                if with_header is None:
                    with_header=header
                    with (out/f.name).open('x',encoding='utf-8-sig',newline='') as fd:fd.write(header)
                require(header==with_header,'csv mismatch')
                with (out/f.name).open('a',encoding='utf8',newline='') as fd:fd.writelines(src)

def run(root,out,n):
    cfg,seq,pins=held.freeze()
    model=study.model()
    extra=dict(sources=batch.sources(),extra=pins)
    design=dict(inputs=trial.inputs(),extra=extra,device=False,parent=trial.PIN,tasks=[list(t) for t in seq],plans=cfg)
    require(load(root/'设计.json')==design,'roster')
    ends=time.monotonic()+2400
    with tempfile.TemporaryDirectory(dir=out.parent) as temp,ProcessPoolExecutor(n) as pool:
        d=Path(temp);done={};seen={}
        while len(done)!=len(seq) or not (root/'回执.json').exists():
            require(time.monotonic()<ends,'timeout')
            for f in done.values():
                if f.done():f.result()
            for i,t in enumerate(seq):
                if i in done:continue
                site,mode,k=t
                def log(mode,k):return root/'U'/mode/k/'lookout'/(site+'-run.json')
                if not all(log(a,b).exists() for a in ('base',mode) for b in (k,'avoid_clear')):continue
                if mode!='base' and not log(mode,k).with_name(site+'-raw.npz').exists():continue
                if time.time()-max(p.stat().st_mtime for p in [log(mode,k),log(mode,'avoid_clear'),log('base',k)])<1:continue
                seen[i]=load(log(mode,k))
                done[i]=pool.submit(audit,(d/str(i),(root,cfg['U'],model,t,seen[i])))
            time.sleep(2)
        for f in done.values():f.result()
        require([seen[i] for i in range(len(seq))]==load(root/'回执.json') and load(root/'设计.json')==design,'receipts')
        merge(d,len(seq),out)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
