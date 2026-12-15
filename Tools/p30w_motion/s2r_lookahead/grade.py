"""Rebuild exposure, simultaneous acquisition, graph output, veto and trajectory using sealed clocks."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from . import split,study as p
from . import rejected
from .study import HERE,OLD,require,read,sha,load,write,save,study
from s2r_sweep.audit import score
from s2r_watch import phase
from s2r_coast import proof

def guard(path,steps,candidate):
    d=load(path.with_name('review.json'))
    events=d['events']
    t=np.array([r['ms'] for r in events])
    pre=np.array([r['status'] in ('ACCEPTED','RUNNING') for r in events])
    stopped=release=start=None
    with np.load(path) as z:
        o=z['observations'];cmd=z['command'];req=z['requested']
        prev=np.vstack([np.zeros((1,3)),cmd[:-1]])
        np.testing.assert_allclose(cmd,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),atol=1e-12,rtol=0)
        require(not req[~o[:,17].astype(bool)].any(),'unauthorized')
        for e,up in zip(events,pre):
            if not candidate:
                require(up==e['permit'] and 'upstream' not in e,'base')
                continue
            ms=e['ms'];j=ms//20
            require(up==e['upstream'] and ms%20==0 and e['range_age']==ms-e['range_ms'],'input')
            if j<len(o):
                require(abs(e['observation'][2]-o[j,4])<1e-9 and o[j,15]==e['serial'] and abs(o[j,16]-e['frame_age'])<1e-6,'packet')
                if not o[j,18]:
                    free=bool(o[j,10] and not o[j,11] and (not o[j,7] or ((e['signal']['clearance_confirmed'] or e.get('new_clear_observation_ms')==ms) and 'stale_credit' not in e)))
                    require(free==e['clear_pair']==e['current_clear'],'clear')
            if start is None and abs(e['observation'][2])>=1.05:start=ms
            if start is not None and release is None:
                valid=0<=e['range_age']<=100 and 0<=e['frame_age']<=230
                require(valid==e['valid_pair'],'age')
                if e['stop'] and e['clear_pair'] and valid:
                    if stopped is None:stopped=ms
                    if ms-stopped>=3000 or ('RESUME' in e['effects'] and e['proof']=='relocalized'):release=ms
                else:stopped=None
            state='pass' if release is not None else 'approach' if start is None else 'wait'
            require(state==e['look'] and bool(up and state!='wait')==e['permit'] and stopped==e['watch_since'],'veto')
        ix=np.searchsorted(t,np.arange(len(o))*20,side='right')-1
        active=np.array([e['permit'] for e in events])[ix]
        require(not np.any(active&~pre[ix]) and not np.any(o[~active,17]),'authority')
        if start is not None:
            i=start//20;j=release//20 if release else len(o)
            require(not np.any(active[i:j]) and not req[i:j].any(),'wait authority')
            zero=np.flatnonzero(~cmd[i:j].any(axis=1))
            zero=int(start+20*zero[0]) if len(zero) else None
        else:zero=None
        duration=0
        for j,row in enumerate(steps):
            before=int(pre[ix[j]])
            row.update(upstream=before,upstream_overlap=before*row['inside_ms'])
            duration+=row['upstream_overlap']
        return dict(upstream_ms=duration,brake_ms=start,planned_zero_ms=zero,confirmed_ms=stopped,release_look_ms=release,
            withheld_ms=int(np.sum(pre[ix]&~active)*20),intent_clean=int(duration==0))

def one(args):
    root,cfg,model,key,r,arm,horizon,group=args
    s,k,a=key
    with patch.object(phase,'MS',horizon):
        out=rejected.negative(root,cfg,key,r,horizon) or score((root,cfg,model,key,r))
    item,=out[0]
    f=root.parent/item['source']
    require(sha(f)==item['trace']==r['record']['trace'],'fingerprint')
    item.update(guard(f,out[3],arm!='native'))
    pulse,events=proof.check(f,True)
    item.update(corrections=pulse['triggers'],source=f.relative_to(root.parents[1] if group!='original' else root.parent).as_posix(),
        strict_both=int(item['chosen'] and item['intent_clean']),device=0)
    for rows in out:
        for row in rows:row.update(strategy=arm,batch=group)
    print('CHECK',group,arm,s,k,item['reason'],item['chosen'],item['upstream_ms'],item['overlap_ms'],flush=True)
    return out

def save_all(out,values):
    groups=[[r for task in rows for r in task] for rows in zip(*values,strict=True)]
    out.mkdir()
    for name,records in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        if records:save(out,name,records)

def audit(root,out,arm,n):
    cfg,seq=split.scheduled()
    meta=dict(parent=p.PIN,config=cfg,tasks=seq,inputs=split.pins(),device=False,extra=None)
    if arm=='wait':
        cfg=p.config();meta.update(config=cfg,inputs=p.inputs());del meta['extra']
    require(load(root/'设计.json')==meta,'frozen')
    model=study.model()
    jobs=[(root,cfg,model,k,r,arm,14000,'original') for k,r in zip(seq,load(root/'回执.json'),strict=True)]
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,jobs))
    save_all(out,values)

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
