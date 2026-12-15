"""Build a single paired table and compare delivery, overlap, geometry, and mission cost."""
import sys
from pathlib import Path
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from . import extension,audit
from .runs import design,world,require,e,run
from .audit import csv_out
GROUPS={'巡检':None,'候位':True,'新时刻':False}

def inputs(base,group,full=True):
    root=base/group
    flag=GROUPS[group]
    cfg,model=design() if flag is None else extension.design(flag)
    frozen=e.receipts.read(root/'设计.json')
    if not full:cfg['jobs']=frozen['jobs']
    require(cfg==frozen,'config '+group)
    if full:records=e.receipts.read(root/'回执.json')
    else:
        files=[root/k/a/(s+'-run.json') for s,k,a in cfg['jobs']]
        records=[e.receipts.read(p) if p.is_file() else None for p in files]
    return [(root,cfg,model,key,rec) for key,rec in zip(cfg['jobs'],records,strict=True) if rec]

def groups(rows):
    keys=['home_x','kind','arm']
    key=lambda r:tuple(r[k] for k in keys)
    for k,rv in groupby(sorted(rows,key=key),key=key):
        g=list(rv)
        gaps=[r['gap_mm'] for r in g if r['gap_mm'] is not None]
        def count(fn):return sum(int(fn(r)) for r in g)
        yield dict(zip(keys,k)) | dict(n=len(g),completed=count(lambda r:r['strict']),passed=count(lambda r:r['clean']),
            signed=count(lambda r:r['signed']),late=count(lambda r:r['overlap_ms']>0),
            late_ms=max(r['overlap_ms'] for r in g),intersect=sum(v<=0 for v in gaps),
            min_mm=min(gaps,default=None),median_mm=median(gaps) if gaps else None,
            still_conflict=count(lambda r:r['initial_static_mm'] is not None and r['initial_static_mm']<=0),
            denied=count(lambda r:r['holds']>0),stable_before=count(lambda r:r['stopped_before']),
            multi=count(lambda r:r['holds']>1),empty=count(lambda r:r['empty_stop']),unneeded=count(lambda r:r['unneeded']),
            masked=count(lambda r:r['screen_frames']>0),before_entry=count(lambda r:r['before_entry']),late_resume=count(lambda r:r['late_resume']),
            median_hold=median(r['hold_ms'] for r in g),completed_ms=median(r['end_ms'] for r in g if r['strict']) if any(r['strict'] for r in g) else None)

def run_all(base,dest,n):
    tasks=[t for g in GROUPS for t in inputs(base,g)]
    with ProcessPoolExecutor(n) as pool:res=list(pool.map(audit.one,tasks))
    dest.mkdir()
    collections=[[] for _ in range(4)]
    for (root,*_),job in zip(tasks,res,strict=True):
        r,=job[0]
        r['source']=str(root.name+'/'+r['source'].split('/',1)[1])
        require(audit.sha(base/r['source'])==r['trace'],'link')
        for block,out in zip(job,collections,strict=True):
            for row in block:row.update(batch=root.name)
            out.extend(block)
    rows=collections[0]
    ref={(r['site'],r['kind'],r['arm'],r['home_x']):r for r in rows}
    require(len(rows)==len(ref)==288 and len(collections[2])==sum(r['signed'] for r in rows),'inventory')
    pairs=[]
    for (s,k,a,h),r in ref.items():
        if a!='lookout':continue
        old=ref[s,k,'sector',h]
        require(all(r[c]==old[c] for c in ('start_ms','first_mask_ms','open_ms','appearance_ms','provider')),'stimulus')
        if k in ('reference','clear','fringe','texture','open'):
            require(r['trace']==old['trace'],'unexpected change '+s+k)
        pairs.append(dict(site=s,kind=k,home_x=h,old=old['trace'],new=r['trace'],same=int(r['trace']==old['trace']),
            both_finished=int(r['strict'] and old['strict']),old_pass=old['clean'],new_pass=r['clean'],
            extra_ms=r['end_ms']-old['end_ms'] if r['strict'] and old['strict'] else None,
            hold_delta=r['hold_ms']-old['hold_ms'],overlap_delta=r['overlap_ms']-old['overlap_ms'],
            gap_delta_mm=r['gap_mm']-old['gap_mm'] if r['gap_mm'] is not None else None))
    for k in extension.cases(True):
        for s in run.SITES:
            for a in world.ARMS:
                b,d=ref[s,k,a,1.2],ref[s,k,a,1.]
                require(all(b[c]==d[c] for c in ('start_ms','first_mask_ms','open_ms','appearance_ms','provider')),'bay match')
    for tag,data in zip(('任务','回执','点检','时序','分组','配对'),[*collections,list(groups(rows)),pairs],strict=True):
        csv_out(dest/(tag+'.csv'),data)
        print(tag,len(data))
if __name__=='__main__':run_all(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
