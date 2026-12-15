"""Contrast active-motion detection and an earliest-permit veto."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import startup,audit
from .audit import HERE,load,sha,require,old,ramp,save,SIX

def examine(base,s,mode):
    tag=startup.ARMS[mode]
    b=base/'开场'/mode/tag/'4/ok'/s
    require((base/'开场日志'/(s+'_'+mode+'.log.rc')).read_text().strip()=='0','runtime')
    f,=b.rglob('trace.npz')
    d=load(b/'单穿/设计.json')
    raw=load(b/'单穿/设计.json')
    parent=load(audit.PREV/'试验/rx20/4/ok'/s/'单穿/设计.json')
    parent.pop('pairpath')
    require(d.pop('frameguard')==dict(**audit.pins(),**startup.pins(mode),treatment=tag)
        and d['d_clock']['profile']==tag,'start settings')
    d['d_clock']['profile']='rx20'
    require(d==parent and not raw['device'],'changed plant')
    doc=load(f.with_name('review.json'));run=load(f.parent.parent/'case.json')
    require(sha(f)==run['npz'] and sha(f.with_name('review.json'))==run['decision']
        and doc['hit'] is None and doc['issue'] is None,'motion integrity')
    with np.load(f) as z:
        v=z['observations'];cmd=z['command'];state=z['plant'];req=z['requested']
        p=audit.PREV/'试验/rx20/4/ok'/s/audit.parents()[s]['source']
        with np.load(p) as r:require(np.array_equal(z['warm'],r['warm']),'starting state')
        require(all(np.isfinite(x).all() for x in (v,cmd,state,req,z['mit'])) and
            z['mit'].shape==(len(v),16,6) and v[-1,0]+20==run['ms']==len(v)*20 and
            doc['layout']==run['site']==s and doc['reason']==run['end']
            and run['route_sha']==audit.parents()[s]['route_sha'],'trial binding')
    durable=mode in ('before','ongoing')
    with patch.object(audit,'window',lambda _:(500,4500 if durable else 2500)):
        cam,c=audit.rerender(b,tag,s,f,doc,d)
        result=audit.verify_stream(b,tag,s,f,v)
    gatefile,=b.rglob(s+'-gate.json')
    evidence=load(gatefile)
    release,=[r for r in evidence if r['t']==3000]
    pre,=[r for r in evidence if r['t']==2980]
    require(pre['phase']=='observe' and not pre['allowed'] and release['age_ms']==v[150,16]
        and 0<=release['age_ms']<=230 and not release['blocked']
        and release['phase']==('review' if mode=='ongoing' else 'pass'),'handover')
    permit=old.first(v[:,17]);motion=old.first(cmd.any(axis=1));fault=old.first(v[:,18])
    with np.load(b/'单穿/guard.npz') as data:
        g=data['monitor'];latest=g[g[:,0]<=3000][-1]
    require(3000-latest[0]<150 and latest[1]==release['serial']==v[150,15]
        and (latest[6]==3)==durable and release['still'] and release['healthy'] and release['free']
        and release['since']==release['arrival']==0 and release['ok'],'release evidence')
    with np.load(next(b.rglob('hold.npz'))) as h:
        active=(h['peak_xy'][160:160+len(v)]>.01)|(h['peak_spin'][160:160+len(v)]>.05)
    zero_ms=None
    if durable:
        zero_ms=ramp(cmd,fault//20)
        if mode=='ongoing':
            post,=[r for r in evidence if r['t']==3020]
            require(post['phase']=='review' and not post['allowed'],'accidental release')
        require(run['outcome']=='REVIEW' and fault is not None and
            v[fault//20:,18].all() and not v[fault//20:,17].any()
            and not req[fault//20:].any() and not active[-5:].any()
            and len(v)*20-fault>=7600 and result['clear_ms'] is not None,'latch after delivery')
        if mode=='ongoing':
            require(fault==3000 and motion is None and permit is None and not req.any() and
                not release['allowed'] and doc['fault']=='bay_observation','unverified start')
        else:
            require(motion==permit==3000 and release['allowed'] and doc['fault']=='camera_stuck'
                and fault==result['first_flag'] and fault>motion,'original response')
    else:
        reference=base/'试验'/tag/'4/ok'/s
        ref,=reference.rglob('trace.npz')
        require(sha(ref)==sha(f) and sha(f.with_name('review.json'))==sha(ref.with_name('review.json'))
            and release['allowed'] and motion==permit==3000 and run['outcome']=='COMPLETED','recovered control')
    start=150;finish=min(len(v),530)
    path=state[start-1:finish]
    drift=float(np.linalg.norm(path[:,:2]-path[0,:2],axis=1).max())*1000
    w,x,y,r=path[:,3:7].T
    yaw=np.unwrap(np.arctan2(2*(w*r+x*y),1-2*(r*r+y*y)))
    return dict(site=s,arm=mode,source=f.relative_to(base).as_posix(),trace=sha(f),gate=sha(gatefile),
        reason=run['end'],released=int(release['allowed']),first_command=motion,
        age_at_release=release["age_ms"],zero_ms=zero_ms,at_release=int(latest[6]),fault_ms=fault,clear_again=result['clear_ms'],
        issued_ticks=int(cmd[start:finish].any(axis=1).sum()),distance_mm=drift,spin_deg=float(abs(yaw-yaw[0]).max()*180/np.pi),
        end_ms=len(v)*20,pairs=cam['pairs'],pixels=cam['pixels'],checked=result['checked'])

def trial(job):
    try:return examine(*job)
    except Exception as exc:raise ValueError(job[1:]) from exc

def gather(dest,root=HERE):
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(trial,[(root,s,p) for s in SIX for p in startup.ARMS]))
    save(dest,'开场',rows)
    print('matched',len(rows))
if __name__=='__main__':gather(*map(Path,sys.argv[1:]))
