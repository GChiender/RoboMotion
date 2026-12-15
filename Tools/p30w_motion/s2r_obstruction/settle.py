"""No changes to receipt thresholds. Failures are preserved independently."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,time,sys
from . import run
from .source import load,HERE,MODES,put,require,sha

def accept(window):return len(window)>=3 and all(window[-3:])

class Wait(run.Rig):
    def follow(self,idx,item):
        start=self.ms
        r=super().follow(idx,item)
        if not r or item['step']['skill']=='inspect':return r
        window=[]
        while self.ms-start<29800:
            require(self.heartbeat()=='RUNNING','delayed step')
            self.idle()
            window.append(self.monitor.stop)
            if accept(window):return self.measure(item)
        return None

def execute(work):
    dest,arm,site,mode,entry,wait=work
    try:
        with patch.object(run,'Rig',Wait if wait else run.Rig):
            result=run.simulate(dest,site,mode,entry,arm)
        require(wait,'did not reproduce failure')
        return result
    except ValueError as error:
        # Preserve the frozen runner exactly. Only inspect the state after the explicit refusal.
        if str(error)!='dispatch':raise
        tb=error.__traceback__
        while tb and tb.tb_frame.f_code!=run.simulate.__code__:tb=tb.tb_next
        require(tb is not None,'no record')
        scope=tb.tb_frame.f_locals
        log=scope['events']
        rig=scope['rig']
        require(log[-1]['ms']==rig.ms and log[-1]['status']=='REVIEW' and
                log[-1]['reason']=='not_stopped' and not rig.monitor.stop,'different rejection')
        folder=scope['folder']
        rig.save(folder)
        put(folder/'log.json',dict(site=site,mode=mode,arm=arm,choices=rig.choices,events=log,
            plans=scope['plans'],replies=scope['replies'],sign=scope['sign'],visits=scope['visits'],
            switch=rig.switch,ms=rig.ms,outcome='review',offline=True,hardware=False,
            refused=dict(peak=rig.monitor.peak,spin=rig.monitor.spin,reproduced=not wait)))
        return arm,site,mode,'review',rig.ms

def todo(maps):
    return [('policy',s,'normal') for s in maps]+[('policy','Z402',m) for m in MODES[1:4]]+[('policy','Z402','occluded')]

def batch(dest,jobs,wait,n):
    for arm in ('policy','baseline'):(dest/arm).mkdir(parents=True)
    data=load()
    put(dest/'设计.json',dict(jobs=jobs,wait=wait,code=sha(Path(__file__)),plan=sha(HERE/'停稳补测.md'),lock=sha(HERE/'冻结.json')))
    with ProcessPoolExecutor(n) as pool:
        futures=[pool.submit(execute,(dest,a,s,m,data[s],wait)) for a,s,m in jobs]
        for f in as_completed(futures):print(*f.result(),flush=True)
if __name__=='__main__':
    wait=sys.argv[1]=='wait'
    cases=todo(load()) if wait else [tuple(j) for j in json.load(open(HERE/'冻结.json'))['runs']
                       if not (HERE/'实跑'/j[0]/(j[1]+'_'+j[2])/'log.json').exists()]
    batch(Path(sys.argv[2]),cases,wait,int(sys.argv[3]))
