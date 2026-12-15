"""Per-window scores aggregated within clips, then equally across clips."""
from .source import *
import numpy as np
import sys
from s2r_hipphase.plant_run import PURE,LEGS
METRICS=('leg8','wheel','gyro','tilt')
def equal(rows,field):
    values={}
    for r in rows:values.setdefault(r['clip'],[]).append(float(r[field])**2)
    if not values or not all(np.isfinite(v).all() for v in values.values()):raise ValueError('no finite group')
    return float(np.sqrt(np.mean([np.mean(values[k]) for k in sorted(values)])))
def select(sides,rest):
    if (set(sides)!={'left','right'} or set(rest)!={(c,k) for c in ('pure','other','D') for k in METRICS}
        or not np.isfinite([*sides.values(),*rest.values()]).all()):raise ValueError('coverage')
    return max(sides.values())<0 and max(rest.values())<=.10
def partition(data):
    groups=dict(pure=PURE,left=PURE[:2],right=PURE[2:],
        other=sorted({r['clip'] for r in data if r['clip'] not in PURE and r['session']=='C'}),
        D=sorted({r['clip'] for r in data if r['session']=='D'}))
    return groups
def run(out,root=HERE,src='物理'):
    raw=read(root/src/'逐窗.csv')
    arms=list(dict.fromkeys(r['arm'] for r in raw))
    groups=partition(raw)
    totals={};sub=[];screens=[]
    limits={k+'_'+z:line for k,line in [('hip',.02),('thigh',.02),('calf',.02),('speed',.15),('gyro',.05)]
            for z in ('xyz' if k=='gyro' else LEGS)}
    limits['tilt']=1.
    for ms in ('40','120','240','480'):
        for name,clips in groups.items():
            part=[x for x in raw if x['ms']==ms and x['clip'] in clips]
            matched=None
            for arm in arms:
                rows=[x for x in part if x['arm']==arm]
                keys=[(x['clip'],x['seed_ns']) for x in rows]
                if matched is None:matched=keys
                require(keys==matched and len(set(keys))==len(keys) and {x[0] for x in keys}==set(clips),'comparison')
                met={k:equal(rows,k) for k in ('hip',*METRICS)}
                data=dict(cohort=name,arm=arm,ms=ms,windows=len(rows),clips=len(clips))
                totals[ms,name,arm]=dict(**data,**met,over=sum(float(x['worst'])>.02 for x in rows),
                   all_ok=sum(all(float(x[k])<=v for k,v in limits.items()) for x in rows))
                for k,v in limits.items():
                    sub.append(dict(**data,axis=k,rmse=equal(rows,k),limit=v,over=sum(float(x[k])>v for x in rows)))
        for arm in arms[1:]:
            def delta(c,k):return totals[ms,c,arm][k]/totals[ms,c,'gap120'][k]-1
            sides={c:delta(c,'hip') for c in ('left','right')}
            rest={(c,k):delta(c,k) for c in ('pure','other','D') for k in METRICS}
            c,k=max(rest,key=rest.get)
            screens.append(dict(ms=ms,arm=arm,**sides,max_other=rest[c,k],cohort=c,metric=k,
                passed=int(select(sides,rest))))
    out.mkdir()
    dump(out/'分组.csv',list(totals.values()))
    dump(out/'各轴.csv',sub)
    dump(out/'初筛.csv',screens)
    for r in totals.values():
        if r['ms']=='480' and r['cohort'] in ('pure','D'):print(r['cohort'],r['arm'],*[round(r[k],5) for k in ('hip',*METRICS,'over','all_ok')])
if __name__=='__main__':run(Path(sys.argv[1]))
