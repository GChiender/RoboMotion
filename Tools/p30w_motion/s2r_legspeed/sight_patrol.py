"""Reintegrate 34 offline orders with an offset low scan.

Usage: python -m s2r_legspeed.sight_patrol DEST WORKERS [SITE|all] [CASE|all]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys
import json
import time
import traceback
import numpy as np
from s2r_firstdiv import red_patrol as old
from s2r_firstdiv.red_patrol import mask_live,patrol,require,sha,read,put,dump
from . import sight_guard as guard

CASES=('clear','low','silent_low','missing_low','missing_clear','blind_low','stale','common_low')
PREV=old.PREV.parents[1]/'task_p30w_s2r_firstdiv/redundant'
PARENT='2467127750636a4cb786f69b5b6d32a1e26cfc6e1f58e285c03f272d76f65077'
PIN='37e2869ea2f4f8ae947645690e467e71fbcacfb8c048dea5a081716ac10df4db'
MOUNT=(.40,.16)

def inputs(site='all',case='all'):
    require(sha(PREV.parent/'SHA256SUMS')==PARENT and sha(PREV/'SHA256SUMS')==PIN,'reference')
    require(case=='all' or case in CASES,'unknown case')
    return [(dict(e,case=c),row) for e,row in old.inputs(site,'low')
            for c in CASES if case in ('all',c)]

def stamp(site,case):
    return dict(offline=True,hardware=False,site=site,case=case,parent=PARENT,baseline=PIN,
                cases=list(CASES),mount=list(MOUNT),prior=old.stamp('all','all'),
                code={p.name:sha(p) for p in [Path(__file__),Path(guard.__file__)]})

def optics(case,first):
    """Only the simulator knows when the foreground is absent from the echo."""
    return case!='low',case=='common_low' and first

def packet(w,pose,local,t,scene,visible,case,first,previous):
    hide_ab,hide_side=optics(case,first)
    ab=mask_live.frame(w,pose,local,scene,scene['boxes'] if hide_ab else visible)
    high=mask_live.frame(w,pose,local,scene,visible,z=.45)
    side=mask_live.frame(w,pose,local,scene,scene['boxes'] if hide_side else visible,mount=MOUNT,
                         loss=mask_live.FRONT if first and case=='blind_low' else None)
    frame=guard.rg.View(t,side.blocked|side.lost,side.short)
    if first and case.startswith('missing_'):frame=None
    if first and case=='stale':frame=previous[3]
    return (*old.simulate(t,'low',False,ab,high,None),frame)

def ready(t,e):
    require(e['case'] in CASES and int(e['capture_ms'])%100==0 and
            int(e['stop_ms'])==int(e['capture_ms'])+40,'stop time')
    return e['reason'] if t>=int(e['stop_ms']) else ''

def proof(folder,event,row):
    if not old.hazard(event['case']):
        row=deepcopy(row)
        row[4][2]['detour']['extra']=[]
    with patch.object(patrol.audit,'trigger',ready):
        return patrol.audit.check_row((folder,(event,row)))[0]

def one(folder,pair):
    event,row=deepcopy(pair)
    site,_,_,_,entry,_=row
    case=event['case']
    scene,extra=entry[1],entry[2]['detour']['extra']
    for box in extra:box[4]=.2
    active=old.hazard(case)
    onset=int(event['solid_ms'])
    capture=(onset+99)//100*100
    watch=guard.rg.Watch()
    scans=[]

    class Room(patrol.dispatch.Environment):
        previous=None
        def __init__(self,s,scene,empty,mode):
            require(mode=='stable' and not empty,'map')
            super().__init__(s,scene,extra,mode)
            require(len(self.extra)>0 and all(abs(self.w.model.geom_size[k,2]-.1)<1.e-8
                                              for k in self.extra),'solid height')

        def sense(self,update=True):
            super().sense(update)
            if not update or self.ms<0:return
            t=self.ms
            require(not self.fault,'navigation')
            if active and t==onset:self.solids(True)
            obs=None
            if t%100==0:
                pose=self.states[-1][[0,1,-1]]
                boxes=scene['boxes']+extra if self.switch is not None else scene['boxes']
                self.previous=packet(self.w,pose,np.array(self.local[t]),t,scene,boxes,case,t==capture,self.previous)
                obs=guard.combine(*self.previous)
                scans.append(guard.encode(self.previous))
            reason=watch.step(t,obs)
            if reason:
                self.fault=reason
                self.samples[-1][6]=1

    with patch.object(patrol.dispatch,'Environment',Room):
        patrol.original.task(folder/case,row)
    dest=patrol.audit.folder_for(folder,event)
    src=patrol.BASE/'巡检/normal'/dest.name
    log=json.loads((dest/'log.json').read_text())
    times=np.array([s[0] for s in scans],dtype='<i4')
    rays=np.stack([s[1] for s in scans])
    tape=dest/'rays.npz'
    with tape.open('xb') as fp:np.savez_compressed(fp,ms=times,views=rays)
    if watch.stop is not None:
        event.update(stop_ms=watch.stop,capture_ms=watch.stop-40,reason=watch.reason)
        brake=proof(folder,event,row)
    else:
        require(log['outcome']=='complete' and log['settled'] and not log['stop'],'incomplete mission')
        for p in src.iterdir():require(sha(dest/p.name)==sha(p),'changed order '+p.name)
        brake=None
    rec=dict(site=site,case=case,outcome=log['outcome'],hazard=int(active),onset_ms=onset,frames=len(scans),
            reason=watch.reason or 'clear',stop_ms=-1 if watch.stop is None else watch.stop,
            scan_sha=sha256(times.tobytes()+rays.tobytes()).hexdigest(),ms=log['ms'],
            trace=sha(dest/'trace.npz'),log=sha(dest/'log.json'),rgb=sha(dest/'sign.npz'),
            receipt=sha(dest/'receipts.json'),tape=sha(tape),capture_ms=capture,
            decision_capture_ms=-1 if watch.stop is None else watch.stop-40)
    return rec,brake

def run(dest,workers,site='all',case='all'):
    require(type(workers) is int and 1<=workers<=14,'workers')
    items=inputs(site,case)
    folder=Path(dest)/'实跑'
    folder.mkdir(parents=True)
    for name in sorted({e['case'] for e,r in items}):(folder/name/'normal').mkdir(parents=True)
    put(folder/'方案.json',stamp(site,case))
    results={};errors=[]
    now=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs={pool.submit(one,folder,pair):i for i,pair in enumerate(items)}
        for job in as_completed(jobs):
            i=jobs[job]
            try:
                results[i]=job.result()
                rec=results[i][0]
                print(len(results),round(time.monotonic()-now,2),rec['site'],rec['case'],
                      rec['reason'],rec['stop_ms'],flush=True)
            except Exception as exc:
                if len(errors)<3:traceback.print_exc()
                errors.append([i,items[i][0]['site'],items[i][0]['case'],repr(exc)])
    if errors:put(folder/'异常.json',errors)
    require(not errors,str(errors[:3]))
    data=[results[i] for i in range(len(items))]
    dump(folder/'工单.csv',[r for r,p in data])
    brakes=[p for r,p in data if p]
    if brakes:dump(folder/'制动.csv',brakes)

def parse(args):
    if not 2<=len(args)<=4:raise ValueError('DEST WORKERS [SITE] [CASE]')
    dest,workers,site,case=(args+['all','all'])[:4]
    require(1<=int(workers)<=14,'workers')
    return Path(dest),int(workers),site,case

if __name__=='__main__':run(*parse(sys.argv[1:]))
