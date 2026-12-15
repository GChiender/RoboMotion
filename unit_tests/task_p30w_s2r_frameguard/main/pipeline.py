"""Audit raw archives once their producers have provided terminal receipts."""
from s2r_frameguard import audit,start_check
from s2r_frameguard.audit import HERE,save
from concurrent.futures import ProcessPoolExecutor,as_completed
import time,sys,json
expected=[*audit.JOBS,*[(s,p) for s in audit.SIX for p in start_check.startup.ARMS]]
pending=list(expected)
out={}
with ProcessPoolExecutor(5) as pool:
    todo={}
    while todo or pending:
        for s,p in pending.copy():
            secondary=p in start_check.startup.ARMS
            f=HERE/('开场日志' if secondary else '日志')/(s+'_'+p+'.log.rc')
            if not f.is_file():continue
            if secondary and p in ('clear','normal'):
                parent='still' if p=='clear' else 'clean'
                if not (HERE/'日志'/(s+'_'+parent+'.log.rc')).is_file():continue
            pending.remove((s,p))
            job=start_check.trial if secondary else audit.compute
            todo[pool.submit(job,(HERE,s,p))]=(s,p)
        for k in list(todo):
            if k.done():
                s,p=todo.pop(k);out[s,p]=k.result()
                print(len(out),s,p,flush=True)
        if todo or pending:time.sleep(2)
dest=HERE/'巡检'
dest.mkdir()
data=[out[k] for k in audit.JOBS]
for name,rows in [('执行',[r for r,c,v in data]),('横穿',[c for r,c,v in data]),('到站',[k for r,c,v in data for k in v]),
    ('开场',[out[s,p] for s in audit.SIX for p in start_check.startup.ARMS])]:
    save(dest,name,rows)
    print(name,len(rows))
