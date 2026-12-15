"""Reintegrate each mission from warmup with post-commit vetoes on the observation clock."""
from .source import *
from .veto import trigger
from s2r_hipphase import patrol as original
from s2r_mapshift import dispatch
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import json,time,sys
CASES=('second_close','late_close','pause','frozen')
EVENTS=HERE.parent/'vision/触发时刻.csv'
def tasks():
    require(sha(OLD.parent/'SHA256SUMS')==PIN and sha(EVENTS)=='aefe01b45d82017f7d8fc253a0fe1c10597851a08364df7f4cb066cd464188e9','timing inputs')
    base={r[0]:r for r in original.panel() if r[1]=='normal'}
    events=[r for r in read(EVENTS) if r['case']!='common_miss']
    require(len(events)==136 and {(x['site'],x['case']) for x in events}=={(s,c) for s in base for c in CASES},'matrix')
    for e in events:trigger(0,e)
    return [(e,base[e['site']]) for e in events]
def stamp():
    return dict(hashes={f.name:sha(f) for f in (EVENTS,Path(__file__),Path(__file__).with_name('veto.py'),HERE/'plan.md')},
                jobs=[[e['site'],e['case'],int(e['stop_ms'])] for e,_ in tasks()],base=original.stamp())
def one(folder,pair):
    e,row=pair
    site,arm,mode,delay,entry,index=row
    out=folder/e['case']
    extra=entry[2]['detour']['extra']
    time_seen=int(e['solid_ms'])
    time_stop=int(e['stop_ms'])
    class Exposure(dispatch.Environment):
        def __init__(self,s,scene,empty,b):
            require(b=='stable' and not empty,'unchanged map')
            super().__init__(s,scene,extra,b)
        def sense(self,update=True):
            super().sense(update)
            if not update:return
            if self.ms==time_seen:self.solids(True)
            require(self.ms<0 or not self.fault,'navigation sensor')
            if self.ms>=time_stop:
                self.fault=trigger(self.ms,e)
                self.samples[-1][6]=int(bool(self.fault))
    with patch.object(dispatch,'Environment',Exposure):
        result=original.task(out,row)
    return result
def run(folder,n,select=None):
    items=select or tasks()
    folder.mkdir()
    put(folder/'计划.json',stamp())
    for c in CASES:(folder/c/'normal').mkdir(parents=True)
    start=time.monotonic();errors=[]
    with ProcessPoolExecutor(n) as pool:
        todo={pool.submit(one,folder,pair):pair[0] for pair in items}
        for i,f in enumerate(as_completed(todo),1):
            e=todo[f]
            try:print(i,round(time.monotonic()-start,2),e['case'],*f.result(),flush=True)
            except Exception as exc:
                if len(errors)<3:__import__('traceback').print_exc()
                errors.append([e['site'],e['case'],str(exc)])
    if errors:put(folder/'异常.json',errors)
    require(not errors,str(errors[:3]))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
