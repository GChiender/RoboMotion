"""Window means are weighted equally within clip, then clips equally within motion."""
from collections import defaultdict
import numpy as np
from .plant_math import directional,need
from s2r_obstruction.review import dump

def average(clips,name):
    need(len(clips)>0 and all(len(c) for c in clips),'missing')
    v=[np.array([r[name] for r in c]) for c in clips]
    need(all(np.isfinite(u).all() for u in v),'invalid')
    if '_bias_' in name:return np.mean([x.mean() for x in v])
    return np.sqrt(np.mean([(x*x).mean() for x in v]))

def report(p,rows,pure,arms,periods,legs,phases):
    grouped=defaultdict(list)
    for r in rows:
        for phase in ('all',r['phase']):
            grouped[r['arm'],r['ms'],phase,r['clip']].append(r)
    names=tuple(dict.fromkeys(r['clip'] for r in rows))
    metrics=tuple(rows[0])[tuple(rows[0]).index('hip'):]
    summary=[]
    signs=[]
    for arm in arms:
        for ms in periods:
            for phase in ('all',*phases):
                for name,clips in [('pure',pure),*((n,[n]) for n in names)]:
                    groups=[grouped[arm,ms,phase,c] for c in clips]
                    baseline=[grouped['record',ms,phase,c] for c in clips]
                    need([[r['b_ns'] for r in g] for g in groups]==
                         [[r['b_ns'] for r in g] for g in baseline],'pairs')
                    key=dict(arm=arm,ms=ms,phase=phase,clip=name)
                    peak=max(max(r['worst'] for r in g) for g in groups)
                    wins=sum(sum(y['hip']>x['hip'] for x,y in zip(g,h,strict=True))
                             for g,h in zip(groups,baseline,strict=True))
                    high=sum(sum(r['worst']>.02 for r in g) for g in groups)
                    summary.append(dict(**key,n=sum(map(len,groups)),peak_worst=peak,
                                worst_gt20mrad=high,wins_vs_record=wins,
                                **{x:average(groups,x) for x in metrics}))
                    if name!='pure':continue
                    for ax in legs:
                        v=[np.array([r['hip_bias_'+ax] for r in g]) for g in groups]
                        fixed,flipped=directional(v,[1,1,-1,-1])
                        signs.append(dict(**key,axis=ax,fixed=int(fixed),flipped=int(flipped),
                           **{c:x.mean() for c,x in zip(pure,v)},
                           **{c+'_positive':(x>0).mean() for c,x in zip(pure,v)}))
    dump(p/'片段.csv',summary)
    dump(p/'方向.csv',signs)
