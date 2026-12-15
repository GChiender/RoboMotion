"""Counterfactual under returns above a short obstacle, using two synthetic planes."""
from .range_run import (pairs,ready,sha256,original,dispatch,Guard,sweep,vote,patch,BASE,audit,stamp,
    Path,sha,dump,require,put,sys,json,ProcessPoolExecutor,HERE)
from copy import deepcopy
def planes(pose,scene,items):
    return (sweep(pose,scene,items),sweep(pose,scene,[[*b[:4],b[4]*.45/.12] for b in items]))
def one(args):
    folder,pair=args
    e,row=deepcopy(pair)
    site,_,_,_,entry,_=row
    scene=entry[1]
    extra=entry[2]['detour']['extra']
    for b in extra:b[4]=.2
    guards=[Guard(),Guard()]
    digest=sha256()
    block=e['case']=='range'
    counts=dict(frames=0,top=0,bottom=0)
    class Room(dispatch.Environment):
        def __init__(self,s,scene,empty,b):
            require(b=='stable' and not empty,'map')
            super().__init__(s,scene,extra,b)
            for idx in self.extra:require(abs(self.w.model.geom_size[idx,2]-.1)<1.e-8,'solid height')
        def sense(self,update=True):
            super().sense(update)
            if not update or self.ms<0:return
            if block and self.ms==int(e['solid_ms']):self.solids(True)
            require(not self.fault,'navigation')
            t=self.ms
            if t%100==0:
                p=self.states[-1][[0,1,-1]]
                expected=planes(self.local[t],scene,scene['boxes'])
                active=self.switch is not None
                measured=planes(p,scene,scene['boxes']+extra if active else scene['boxes'])
                counts['frames']+=1
                for label,d,model,guard in zip(('top','bottom'),measured,expected,guards,strict=True):
                    biased=d+.05
                    digest.update(biased.tobytes());digest.update(model.tobytes())
                    guard.step(t,biased,model)
                    if active and guards[1].time is None:counts[label]+=int(vote(biased,model))
            else:
                for g in guards:g.step(t)
            if any(g.time is not None for g in guards):
                self.fault='range'
                self.samples[-1][6]=1
    with patch.object(dispatch,'Environment',Room):original.task(folder/e['case'],row)
    dest=audit.folder_for(folder,e)
    src=BASE/'巡检/normal'/(site+'_stable')
    d=json.loads((dest/'log.json').read_text())
    require(guards[0].time is None,'unexpected upper return')
    t=guards[1].time
    if block:
        require(t is not None and int(e['solid_ms'])<=t-40 and counts['bottom']==1,'low plane')
        e.update(stop_ms=t,reason='range',capture_ms=t-40)
        with patch.object(audit,'trigger',ready):proof,_=audit.check_row((folder,(e,row)))
    else:
        require(d['outcome']=='complete' and t is None and d['settled'] and not d['stop'],'normal')
        for f in src.iterdir():require(sha(dest/f.name)==sha(f),'normal '+f.name)
        proof=None
    print(site,e['case'],t,counts,flush=True)
    return dict(site=site,case=e['case'],outcome=d['outcome'],scan_sha=digest.hexdigest(),**counts,
        trace=sha(dest/'trace.npz'),log=sha(dest/'log.json'),rgb=sha(dest/'sign.npz'),receipt=sha(dest/'receipts.json')),proof
def run(folder,n,selected=None):
    folder.mkdir()
    for k in ('range','clear'):(folder/k/'normal').mkdir(parents=True)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(one,[(folder,p) for p in (selected or pairs())]))
    dump(folder/'工况.csv',[r for r,p in results])
    dump(folder/'制动.csv',[p for r,p in results if p])
    put(folder/'方案.json',dict(prior=stamp(),code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('scan.py'),HERE/'低障.md']}))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
