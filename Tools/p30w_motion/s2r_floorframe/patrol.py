"""Integrate self-occlusion and double plane scans into simulation-only order handling."""
from s2r_contactbias.range_run import (pairs,sha256,original,dispatch,patch,BASE,audit,stamp as prior)
from .source import *
from . import mask_live
from .guard import Watch
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,json,time,numpy as np
CASES=('clear','low','drift','glare','empty','stale')
def tasks():
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    return [(dict(e,case=case),r) for e,r in pairs() if e['case']=='range' for case in CASES]
def stamp():
    return dict(prior=prior(),files={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('guard.py'),
        Path(mask_live.__file__),HERE/'巡检.md']},cases=list(CASES))
def ready(t,e):
    require(e['case'] in CASES[1:] and int(e['capture_ms'])%100==0 and int(e['stop_ms'])==int(e['capture_ms'])+40,'time')
    return e['reason'] if t>=int(e['stop_ms']) else ''
def checked(folder,pair):
    e,row=deepcopy(pair)
    if e['case']=='empty':row[4][2]['detour']['extra']=[]
    with patch.object(audit,'trigger',ready):return audit.check_row((folder,(e,row)))
def one(args):
    folder,pair=args
    e,row=deepcopy(pair)
    site,_,_,_,entry,_=row
    scene=entry[1]
    extra=entry[2]['detour']['extra']
    for b in extra:b[4]=.2
    guard=Watch()
    digest=sha256()
    case=e['case'];active=case not in ('clear','empty')
    onset=int(e['solid_ms']);first=(onset+99)//100*100
    scans=[]
    class Room(dispatch.Environment):
        previous=None
        def __init__(self,s,scene,empty,b):
            require(b=='stable' and not empty,'map')
            super().__init__(s,scene,extra,b)
            for idx in self.extra:require(abs(self.w.model.geom_size[idx,2]-.1)<1.e-8,'solid height')
        def sense(self,update=True):
            super().sense(update)
            if not update or self.ms<0:return
            t=self.ms
            if active and t==onset:self.solids(True)
            require(not self.fault,'navigation')
            packet=None
            if t%100==0:
                p=self.states[-1][[0,1,-1]]
                loc=np.array(self.local[t])
                if case=='drift':loc+=np.array([.01,0.,np.deg2rad(.6)])
                boxes=scene['boxes']+extra if self.switch is not None else scene['boxes']
                glare=case in ('glare','empty') and t==first
                low=mask_live.frame(self.w,p,loc,scene,boxes,loss=mask_live.FRONT if glare else None)
                high=mask_live.frame(self.w,p,loc,scene,boxes,z=.45)
                for f in (low,high):
                    for v in (f.blocked,f.lost,f.short):digest.update(v.tobytes())
                current=(t,low.alarm or high.alarm,low.blind or high.blind)
                packet=self.previous if case=='stale' and t==first else current
                self.previous=current
                scans.append(dict(site=site,case=case,ms=t,sensor_ms=packet[0],occupied=int(packet[1]),blind=int(packet[2]),
                   low_block=int(low.blocked.sum()),high_block=int(high.blocked.sum()),low_short=int(low.short.sum()),
                   high_short=int(high.short.sum()),lost=int(low.lost.sum()),active=int(self.switch is not None)))
            notice=guard.step(t,packet)
            if notice:
                self.fault=notice
                self.samples[-1][6]=1
    with patch.object(dispatch,'Environment',Room):original.task(folder/case,row)
    dest=audit.folder_for(folder,e)
    src=BASE/'巡检/normal'/(site+'_stable')
    d=json.loads((dest/'log.json').read_text())
    if case!='clear':
        t=guard.stop
        require(t is not None and onset<=t-40 and d['stop']['request']==t,'decision '+str((site,case,t,onset,guard.reason)))
        e.update(stop_ms=t,reason=guard.reason,capture_ms=t-40)
        proof,_=checked(folder,(e,row))
    else:
        require(d['outcome']=='complete' and guard.stop is None and d['settled'] and not d['stop'],'normal '+str((site,guard.stop)))
        for f in src.iterdir():require(sha(dest/f.name)==sha(f),'normal '+f.name)
        proof=None
    rec=dict(site=site,case=case,outcome=d['outcome'],hazard=int(active),onset_ms=onset,frames=len(scans),
        reason=guard.reason or 'clear',stop_ms=guard.stop if guard.stop is not None else -1,scan_sha=digest.hexdigest(),ms=d['ms'],
        trace=sha(dest/'trace.npz'),log=sha(dest/'log.json'),rgb=sha(dest/'sign.npz'),receipt=sha(dest/'receipts.json'))
    return rec,proof,scans
def run(folder,n,selected=None):
    items=selected or tasks()
    folder.mkdir()
    for k in CASES:(folder/k/'normal').mkdir(parents=True)
    put(folder/'方案.json',stamp())
    results={};errors=[];now=time.monotonic()
    with ProcessPoolExecutor(n) as pool:
        jobs={pool.submit(one,(folder,p)):i for i,p in enumerate(items)}
        for f in as_completed(jobs):
            i=jobs[f]
            try:
                results[i]=f.result()
                r=results[i][0]
                print(len(results),round(time.monotonic()-now,2),r['site'],r['case'],r['reason'],r['stop_ms'],flush=True)
            except Exception as ex:
                errors.append([i,items[i][0]['site'],items[i][0]['case'],str(ex)])
                if len(errors)<4:__import__('traceback').print_exc()
    if errors:put(folder/'异常.json',errors)
    require(not errors,str(errors[:4]))
    data=[results[i] for i in range(len(items))]
    dump(folder/'工单.csv',[r for r,p,s in data])
    brakes=[p for r,p,s in data if p]
    if brakes:dump(folder/'制动.csv',brakes)
    dump(folder/'扫描.csv',[x for r,p,s in data for x in s])
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
