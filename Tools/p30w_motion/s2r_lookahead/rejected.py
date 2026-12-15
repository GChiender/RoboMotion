"""Retain negative trials that cannot be represented as reviewed, fully observed successes."""
from s2r_blind import audit
from s2r_vantage.metrics import stationary
from s2r_impact.score import episodes
from .study import load,sha,require
import numpy as np

def negative(root,cfg,key,rec,horizon):
    s,k,a=key
    folder=root/k/a
    f,=(folder.rglob(s+'_sr9_flat_clean/trace.npz'))
    log=load(f.with_name('review.json'))
    require(sha(f)==rec['record']['trace'] and rec==load(folder/(s+'-run.json')) and
        rec['pose']==sha(folder/(s+'-body.npz')),'raw negative')
    ev=log['events']
    locked=[e for e in ev if e['status']=='REVIEW']
    if not locked:return None
    cut=locked[0]['ms'];i=cut//20
    with np.load(f) as z,np.load(folder/(s+'-body.npz')) as pos,np.load(f.parent.parent/'hold.npz') as h:
        o=z['observations'];cmd=z['command'];end=len(o)*20
        c=cfg['conditions'][k][s]
        last=c['at']+c['start']+(4000/c['speed'] if c['speed'] else 3980)
        tail=np.flatnonzero(cmd[i:].any(axis=1))
        short=end<last
        if not short and not len(tail):return None
        require(all(not e['permit'] and e['status']=='REVIEW' and {'STOP','ALERT'}<=set(e['effects'])
                    for e in ev if e['ms']>=cut) and not o[i:,17].any() and not z['requested'][i:].any(),'active review')
        require(log['reason'] in ('handoff_timeout','action_timeout'),'unexpected review')
        if log['reason']=='action_timeout':
            require(cut-max(e['ms'] for e in ev if e['status']=='ACCEPTED')==30000,'deadline')
        require(len(tail)==0 or np.array_equal(tail,np.arange(len(tail))) and not cmd[-1].any(),'ramp')
        n=min(end,horizon)//20
        q=pos['q']
        require(len(q)==40*n+1 and np.all(np.isfinite(q)),'captured window')
        inside=audit.geometry(c,q)[1][:-1]
        ms=inside.reshape(n,40).sum(axis=1)*.5
        j=np.searchsorted([e['ms'] for e in ev],np.arange(n)*20,side='right')-1
        g=np.asarray([e['permit'] for e in ev],int)[j]
        taken=o[:n,17].astype(int)
        require((taken<=g).all(),'valid')
        encounters=episodes(inside,taken,o[:n,7]);rows=[]
        for m,row in enumerate(encounters):
            still=stationary(row['start'],h['peak_xy'][160:],h['peak_spin'][160:],taken,g,cmd)
            rows.append(dict(site=s,kind=k,layout='new',event=m+1,still=int(still),**row))
        ticks=[dict(site=s,kind=k,t=j*20,graph=g[j],enabled=taken[j],inside_ms=v,overlap_ms=v*taken[j],
                    graph_overlap_ms=v*g[j]) for j,v in enumerate(ms)]
        phase='empty' if not c['target'] else 'lane' if c['speed'] else 'unmarked'
        row=dict(site=s,kind=k,phase=phase,reason=log['reason'],entry_ms=rows[0]['start'] if rows else None,
           episodes=len(rows),all_still=int(all(e['still'] for e in rows)),overlap_ms=float(ms@taken),high_ms=float(ms@g),
           truncated=int(short),horizon_ms=n*20,end_ms=end,review_ms=cut,post_review_nonzero=len(tail),
           signed=sum(1 for r in log['replies'] if r['accepted'] and log['tasks'][r['index']][-1]),steps=len(log['replies']),
           chosen=0,strict=0,source=f.relative_to(root.parent).as_posix(),trace=sha(f),rejected=1)
        return [[row],[],[],ticks,rows]
