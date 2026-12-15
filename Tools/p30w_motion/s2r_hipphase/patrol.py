"""Dispatch simulation through the frozen map agent, explicitly scheduling image delivery."""
from .source import *
from .delivery import Queue
from s2r_mapshift import source as src,freeze,dispatch
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import json,time,sys
MODES=dict(normal='stable',retry='stable',lag='stable',blink='blink',reopen='reopen',late='late')
TABLE=HERE.parent/'frame/复核时差.csv'
def panel():
    require(sha(TABLE)=='4b10d86bf181e01e606870159fa143d9e1648f4c5950679a0c79aae35b9bef9b','timing')
    timing=[r for r in read(TABLE) if r['separate']=='1']
    entries=sorted(read(src.MAPS/'场景.csv'),key=lambda r:r['grid_cm'])
    old=src.excluded()|{r['family'] for r in src.panel()}
    rows=[r for r in entries if r['family'] not in old]
    chosen={}
    for r in rows:chosen.setdefault(r['family'],r)
    sites=list(chosen.values())
    sites.append(next(r for r in rows if r['shape'] not in {s['shape'] for s in sites}))
    require(len({s['shape'] for s in sites})==len(timing)==34 and len(chosen)==33,'worlds')
    geo,plans=[json.loads((src.MAPS/(n+'.json')).read_text()) for n in ('几何','预案')]
    return [(s['site'],arm,mode,int(w['delay20_ms']),(s,geo[s['site']],plans[s['site']]),w['index'])
          for s,w in zip(sites,timing,strict=True) for arm,mode in MODES.items()]
def stamp():
    freeze.check()
    require(sha(OLD.parent/'SHA256SUMS')==PIN,'parent')
    return dict(parent=PIN,offline=True,files={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('delivery.py'),
       TABLE,src.MAPS/'几何.json',src.MAPS/'预案.json',src.HERE/'冻结.json']},jobs=[[*r[:4],r[-1]] for r in panel()])
def task(dest,row):
    site,arm,mode,delay,entry,index=row
    folder=dest/arm/(site+'_'+mode)
    gate=Queue(delay,arm)
    class Room(dispatch.Environment):
        def sense(self,update=True):
            super().sense(update)
            if update:gate.step(self.ms,bool(self.monitor.stop))
    with patch.object(dispatch,'Environment',Room),patch.object(dispatch,'EpochGate',lambda:gate):
        result=dispatch.run(folder,site,mode,entry)
    require(gate.pending is None,'incomplete')
    put(folder/'receipts.json',dict(arm=arm,index=index,delay=delay,rows=gate.rows))
    return result
def run(dest,selected,n):
    dest.mkdir()
    put(dest/'计划.json',stamp())
    for arm in {r[1] for r in selected}:(dest/arm).mkdir()
    with ProcessPoolExecutor(n) as pool:
        start=time.monotonic()
        todo={pool.submit(task,dest,r):r for r in selected}
        errors=[]
        for i,f in enumerate(as_completed(todo),1):
            try:print(i,round(time.monotonic()-start,1),todo[f][1],*f.result(),flush=True)
            except Exception:
                if len(errors)<4:__import__('traceback').print_exc()
                errors.append(todo[f][:4])
        if errors:put(dest/'异常.json',errors)
        require(not errors,str(errors[:3]))
if __name__=='__main__':run(HERE/'巡检',panel(),int(sys.argv[1]))
