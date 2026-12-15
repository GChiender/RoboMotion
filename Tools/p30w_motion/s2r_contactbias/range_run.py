"""Supplement independent sensing. No activation timestamps are delivered to Guard."""
from .patrol import *
from .scan import Guard,sweep,vote
from . import audit
from .audit import BASE
from hashlib import sha256
def pairs():
    records=tasks()
    arms={r[0]:r for e,r in records}
    return [(dict(r,case=name),arms[r['site']]) for r in read(EVENTS) if r['case']=='common_miss'
        for name in ('range','clear')]
def ready(t,e):
    require(e['case']=='range' and int(e['capture_ms'])%100==0 and int(e['stop_ms'])==int(e['capture_ms'])+40,'scan time')
    return 'range' if t>=int(e['stop_ms']) else ''
def one(args):
    folder,(e,row)=args
    site,_,_,_,entry,_=row
    scene=entry[1]
    guard=Guard()
    digest=sha256()
    extra=entry[2]['detour']['extra']
    block=e['case']=='range'
    counts=dict(frames=0,short=0,front=0,plus=0,minus=0,both=0)
    class Room(dispatch.Environment):
        def __init__(self,s,scene,empty,b):
            require(b=='stable' and not empty,'map')
            super().__init__(s,scene,extra,b)
        def sense(self,update=True):
            super().sense(update)
            if not update or self.ms<0:return
            if block and self.ms==int(e['solid_ms']):self.solids(True)
            require(not self.fault,'navigation')
            t=self.ms
            if t%100==0:
                p=self.states[-1][[0,1,-1]]
                expect=sweep(self.local[t],scene,scene['boxes'])
                active=self.switch is not None
                measured=sweep(p,scene,scene['boxes']+extra if active else scene['boxes'])
                digest.update(measured.tobytes());digest.update(expect.tobytes())
                counts['frames']+=1
                stop=guard.step(t,measured,expect)
                if active and guard.time is None:
                    front=measured.copy();front[61:-60]=expect[61:-60]
                    counts['front']+=int(vote(front,expect))
                    low=sweep(p,scene,scene['boxes']+[[*b[:4],.2] for b in extra])
                    counts['short']+=int(vote(low,expect))
                    counts['minus']+=int(vote(measured-.05,expect))
                    counts['plus']+=int(vote(measured+.05,expect))
                    counts['both']+=int(vote(measured,expect))
            else:stop=guard.step(t)
            if stop:
                self.fault='range'
                self.samples[-1][6]=1
    with patch.object(dispatch,'Environment',Room):
        result=original.task(folder/e['case'],row)
    dest=audit.folder_for(folder,e)
    src=BASE/'巡检/normal'/(site+'_stable')
    d=json.loads((dest/'log.json').read_text())
    if block:
        require(guard.time is not None and int(e['solid_ms'])<=guard.time-40 and counts['both']==1,'no capture')
        e.update(stop_ms=guard.time,reason='range',capture_ms=guard.time-40)
        with patch.object(audit,'trigger',ready):
            proof,_=audit.check_row((folder,(e,row)))
    else:
        require(d['outcome']=='complete' and guard.time is None and d['settled'] and not d['stop'],'normal')
        for f in src.iterdir():
            require(sha(dest/f.name)==sha(f),'different normal '+f.name)
        proof=None
    print(site,e['case'],guard.time,counts,flush=True)
    return dict(site=site,case=e['case'],outcome=d['outcome'],scan_sha=digest.hexdigest(),**counts,
        trace=sha(dest/'trace.npz'),log=sha(dest/'log.json'),rgb=sha(dest/'sign.npz'),receipt=sha(dest/'receipts.json')),proof
def run(folder,n,selected=None):
    folder.mkdir()
    for k in ('range','clear'):(folder/k/'normal').mkdir(parents=True)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(one,[(folder,p) for p in (selected or pairs())]))
    dump(folder/'工况.csv',[r for r,p in results])
    dump(folder/'制动.csv',[p for r,p in results if p])
    put(folder/'方案.json',dict(prior=stamp(),code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('scan.py'),HERE/'测距.md']}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
