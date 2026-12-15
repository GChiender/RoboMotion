"""Additional runs on already evaluated maps and an alternative measured timing tape."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from contextlib import nullcontext
import sys
from . import fresh as q,pulse,long_route as alt
from .batch import m,require,csv_out,train,run
PLAN=train.PLAN.with_name('extension.md')

def one(job):
    o,out,model,new,margin,s,z,data=job
    with pulse.options(),(alt.overlay(data) if data is not None else nullcontext()):
        return q.task((o,out,model,new,margin,s,'pulse',z))
def design(o,trained,before,history):
    model,new,cfg,rows,tasks=q.setup(o,trained)
    require(m.load(before/'设计.json')==cfg,'test group')
    maps,_,_=run.setup(o)
    data=alt.load(history,'C')
    design=dict(old=m.sha(before/'设计.json'),plan=m.sha(PLAN),controller=m.sha(Path(pulse.__file__)),
               implementation=m.sha(Path(__file__)),timing=m.sha(history/'delivery/full.jsonl'),
               jobs=[[s,z] for s in cfg['sites'] for z in q.SURFACES]+[['P11','DW']])
    return model,new,cfg,maps,data,design

def launch(o,trained,before,history,out,n):
    model,new,cfg,maps,data,plan=design(o,trained,before,history)
    require(1<=n<=20,'workers')
    out.mkdir();m.write(out/'设计.json',plan)
    for z in ('DW','W','C/DW'):
        root=out/z/'pulse'
        run.prepare(root,maps if z.startswith('C') else cfg['sites'])
        if z=='W':(root/'sync100/late/45/normal/normal/bounded/W/ramp').mkdir(parents=True)
    args=[(o,out/'C' if s=='P11' else out,model,new,cfg['meta']['margin'],s,z,data if s=='P11' else None) for s,z in plan['jobs']]
    with ProcessPoolExecutor(n) as pool:
        result=list(pool.map(one,args[::-1]))
    m.write(out/'完成.json',result[::-1])

if __name__=='__main__':launch(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
