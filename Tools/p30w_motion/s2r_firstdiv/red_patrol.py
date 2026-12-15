"""Reintegrate independent patrols with two ideal co-registered low readout channels.

Usage: python -m s2r_firstdiv.red_patrol DEST WORKERS [SITE|all] [CASE|all]
All output files are local. Only simulated messages can reach the stop decision.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import time
import traceback
import numpy as np
from s2r_floorframe import mask_live,patrol
from s2r_floorframe.source import HERE as PREV,require,read,put,dump,sha
from . import red_guard as rg

CASES=('clear','low','single_clear','single_low','common_clear','common_low','stale','split_low')
PARENT='a04f4c579b18cf58e6937fc67e5ca199bb36f18c95cbd72f6136e80c7f9605f4'
EVEN=mask_live.FRONT & (np.arange(360)%2==0)
ODD=mask_live.FRONT & ~EVEN

def inputs(site='all',case='all'):
    require(sha(PREV.parent/'SHA256SUMS')==PARENT,'parent')
    items=[(e,r) for e,r in patrol.tasks() if e['case']=='low']
    sites={e['site'] for e,r in items}
    require(len(items)==len(sites)==34 and (site=='all' or site in sites),'unknown site')
    require(case=='all' or case in CASES,'unknown case')
    return [(dict(e,case=name),r) for e,r in items if site in ('all',e['site'])
            for name in CASES if case in ('all',name)]

def stamp(site,case):
    return dict(offline=True,hardware=False,site=site,case=case,parent=PARENT,
                cases=list(CASES),prior=patrol.stamp(),code={p.name:sha(p) for p in
                [Path(__file__),Path(rg.__file__),Path(mask_live.__file__)]})

def simulate(t,case,inject,low,high,previous):
    """Sensor model only. The controller has no access to this schedule or the scene."""
    def view(f,loss=None):
        unavailable=f.blocked|f.lost
        if loss is None:return rg.View(t,unavailable,f.short)
        return rg.View(t,unavailable|loss,f.short & ~loss)
    a=b=view(low)
    if inject:
        if case.startswith('single_'):a=view(low,mask_live.FRONT)
        if case.startswith('common_'):a=b=view(low,mask_live.FRONT)
        if case=='split_low':a,b=view(low,EVEN),view(low,ODD)
        if case=='stale':a=previous[0]
    return a,b,view(high)

def ready(t,e):
    require(e['case'] in CASES and int(e['capture_ms'])%100==0 and
            int(e['stop_ms'])==int(e['capture_ms'])+40,'stop time')
    return e['reason'] if t>=int(e['stop_ms']) else ''

def hazard(case):
    return not case.endswith('clear')

def proof(folder,event,row):
    if not hazard(event['case']):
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
    active=hazard(case)
    onset=int(event['solid_ms'])
    capture=(onset+99)//100*100
    watch=rg.Watch()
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
            packet=None
            if t%100==0:
                pose=self.states[-1][[0,1,-1]]
                loc=np.array(self.local[t])
                boxes=scene['boxes']+extra if self.switch is not None else scene['boxes']
                low=mask_live.frame(self.w,pose,loc,scene,boxes)
                high=mask_live.frame(self.w,pose,loc,scene,boxes,z=.45)
                self.previous=simulate(t,case,t==capture,low,high,self.previous)
                packet=rg.combine(*self.previous)
                scans.append(rg.pack(self.previous))
            reason=watch.step(t,packet)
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
            receipt=sha(dest/'receipts.json'),tape=sha(tape),capture_ms=capture)
    return rec,brake

def run(dest,workers,site='all',case='all'):
    require(type(workers) is int and 1<=workers<=16,'workers')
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
    require(1<=int(workers)<=16,'workers')
    return Path(dest),int(workers),site,case

if __name__=='__main__':run(*parse(sys.argv[1:]))
