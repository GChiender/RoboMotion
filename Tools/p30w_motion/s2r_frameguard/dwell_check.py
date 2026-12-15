"""Independent re-evaluation of six identical same-side deliveries since release."""
import numpy as np
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import audit,dwell
from .audit import HERE,require,load,sha,save,old,ramp,end
from .run import SITES
def count(images,seq,arrival,permit):
    # Byte comparison without hashes or the decision class.
    n=len(seq)
    streak=np.ones((n,2),int)
    for j in range(1,n):
        if seq[j]-seq[j-1]==1 and arrival[j-1]>permit:
            for i in (0,1):
                if np.array_equal(images[j-1,i],images[j,i]):streak[j,i]=1+streak[j-1,i]
    return streak

def examine(base,mode,s):
    ref=mode=='control'
    arm='clean' if mode in ('control','normal') else 'rear'
    root=base/'试验' if ref else base/'持续'/mode
    b=root/arm/'4/ok'/s
    f,=b.rglob('trace.npz')
    with np.load(f) as z:
        v=z['observations'];state=z['plant'];req=z['requested'];cmd=z['command']
        require(z['mit'].shape==(len(v),16,6) and all(np.isfinite(x).all() for x in (v,state,z['mit'],cmd,req)),'trace')
        with np.load(next((base/'试验/clean/4/ok'/s).rglob('trace.npz'))) as r:require(np.array_equal(z['warm'],r['warm']),'start')
    permit=old.first(v[:,17])
    gate=load(next(b.rglob('*-gate.json')))
    require(gate[-1]['allowed'] and gate[-1]['t']==permit==3000,'actual first grant')
    with np.load(b/'单穿/guard.npz') as z:g=z['monitor']
    with np.load(next(b.rglob(s+'-rgb.npz'))) as z:
        im=z['rgb'].reshape(-1,2,54*96*3)
    n=len(g)
    streak=count(im,g[:,1],g[:,0],permit)
    longer=np.sum((streak>=6)*np.array([1,2]),axis=1)
    if ref:return dict(site=s,delivered=n,streak_front=int(max(streak[:,0])),streak_rear=int(max(streak[:,1])),
        extra=int(np.any(longer)),trace=sha(f))
    require((base/'持续日志'/(s+'_'+mode+'.log.rc')).read_text().strip()=='0','terminated')
    doc=load(f.with_name('review.json'));case=load(f.parent.parent/'case.json')
    d=load(b/'单穿/设计.json')
    d0=load(audit.PREV/'试验/rx20/4/ok'/s/'单穿/设计.json')
    d0.pop('pairpath')
    require(d.pop('frameguard')==dict(**audit.pins(),**dwell.pins(mode),treatment=arm) and
        d['d_clock']['profile']==arm and not d['device'],'configuration')
    d['d_clock']['profile']='rx20'
    require(d==d0 and case['site']==doc['layout']==s and case['npz']==sha(f) and
        case['decision']==sha(f.with_name('review.json')) and case['route_sha']==audit.parents()[s]['route_sha']
        and doc['issue'] is None and doc['hit'] is None and case['ms']==len(v)*20,'registration')
    dur=(11000,13000) if mode=='late' else (7900,9900)
    base_recompute=audit.recompute
    def compare(*args):
        data=base_recompute(*args)
        require(len(data)==len(longer),'length')
        data[:,2]|=longer;data[:,3]=np.maximum.accumulate(data[:,2]>0)
        return data
    with patch.object(audit,'recompute',compare),patch.object(audit,'window',lambda _:dur):
        cam,c=audit.rerender(b,arm,s,f,doc,d)
        w=audit.verify_stream(b,arm,s,f,v)
    fault=old.first(v[:,18]);zero=quiet=shift=None
    if mode=='normal':
        peer=next((base/'试验/clean/4/ok'/s).rglob('trace.npz'))
        require(fault is None and sha(peer)==sha(f) and sha(peer.with_name('review.json'))==case['decision']
            and case['outcome']=='COMPLETED','healthy trace')
    else:
        require(case['outcome']=='REVIEW' and doc['fault']==case['end']=='camera_stuck'
            and fault==w['first_flag']==w['matched_ms'] and w['clear_ms'] is not None and not w['outside']
            and w['flag_side']&2 and len(v)*20-fault>=7600,'response')
        i=fault//20
        with np.load(next(b.rglob('hold.npz'))) as h:
            active=(h['peak_xy'][160:160+len(v)]>.01)|(h['peak_spin'][160:160+len(v)]>.05)
        require(v[i:,18].all() and not req[i:].any() and not v[i:,17].any() and not active[-5:].any(),'latch')
        zero=ramp(cmd,i);quiet=end(active[i:])
        shift=float(1000*np.max(np.linalg.norm(state[i:,:2]-state[i-1,:2],axis=1)))
    return dict(site=s,arm=mode,trace=sha(f),source=f.relative_to(base).as_posix(),pairs=cam['pairs'],
        monitor=w['monitor'],fault_ms=fault,first_rx=w['first_rx'],latency_ms=w['latency_ms'],from_rear_ms=w['from_rear_ms'],
        recovered_ms=w['clear_ms'],zero_ms=zero,quiet_ms=quiet,travel_mm=shift,reason=case['end'])

def trial(job):
    try:return examine(*job)
    except Exception as exc:raise ValueError(job[1:]) from exc
def gather(dest,src=HERE):
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(trial,[(src,'control',s) for s in SITES]+[(src,p,s) for p,s in dwell.tasks()]))
    save(dest,'长重复正常',rows[:32]);save(dest,'长重复',rows[32:])
    print('MATCH 32 held traces + 40 physical runs')
if __name__=='__main__':gather(*map(Path,sys.argv[1:]))
