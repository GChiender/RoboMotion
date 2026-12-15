"""Compare only identical axis and first-edge sets across all candidates."""
from pathlib import Path
import sys
from statistics import mean
import mujoco as mj
from .sign_math import align,MS
from .sign_trace import real,execute,CLIPS,MODELS,PIN,sha,BASE,src,require

def score(rows,arm,segment,kind):
    subset=[d for d in rows if d['arm']==arm and segment in ('all',d['clip']) and kind in ('all',d['kind'])]
    def total(field):return sum(d[field] for d in subset)
    def mae(field=None):
        a=[abs(d['delta_ns'])/MS for d in subset if not field or d[field]]
        return mean(a) if a else None
    return dict(arm=arm,clip=segment,kind=kind,n=len(subset),
            within=sum(d['screen4']=='within' for d in subset),
            uncertain=sum(d['screen4']=='uncertain' for d in subset),
            outside=sum(d['screen4']=='outside' for d in subset),
            first_sign=total('first_sign_match'),stable_sign=total('stable_sign_match'),
            same_mode=total('mode_match'),unclear_mode=total('unclear_mode'),different_mode=total('different_mode'),
            eligible=total('eligible'),strict=total('strict'),shared=total('shared'),
            all_mae_ms=mae(),eligible_mae_ms=mae('eligible'),shared_mae_ms=mae('shared'))

def export(batch,dest):
    records,groups=zip(*batch)
    edges=[d for group in groups for d in group]
    shared=align(edges,MODELS,{(k,a) for k in CLIPS for a in src.NAMES})
    for d in edges:
        d['shared']=int((d['clip'],d['axis']) in shared)
        states=[d[g+'_phase'] for g in ('real','sim','native')]
        d['unclear_mode']=int('ambiguous' in states)
        d['different_mode']=int(not (d['mode_match'] or d['unclear_mode']))
    totals=[score(edges,p,k,c) for k in ('all',*CLIPS) for c in ('all','leg','wheel') for p in MODELS]
    require(len(records)==12 and len(edges)==192 and len(totals)==45,'coverage')
    require(all(x['mode_match']+x['unclear_mode']+x['different_mode']==1 for x in edges),'mode')
    dest.mkdir()
    real.table(dest/'首动.csv',edges)
    real.table(dest/'分组.csv',totals)
    real.table(dest/'来源.csv',records)
    real.save(dest/'摘要.json',dict(models=list(MODELS),clips=list(CLIPS),device=False,independent=False,
        previous=PIN,plan=sha(BASE/'plan.md'),mujoco=mj.__version__,urdf=src.SHA,
        code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('sign*.py'))},
        shared=len(shared),axes=len(edges),strict=sum(d['strict'] for d in edges)))
    print('MATCH sign',len(records),len(edges),len(shared))

if __name__=='__main__':export(execute(3),Path(sys.argv[1]))
