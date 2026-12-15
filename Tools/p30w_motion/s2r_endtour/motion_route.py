"""Post-hoc, complementary decomposition of the gap-arm score. No new rollout."""
import numpy as np
from .motion import check

def inside(f,t):
    check(f.shape==(16,) and np.isfinite(f).all() and f.min()>=-1.e-8 and np.isfinite(t),'load range')
    return bool(f.min()<=t<=f.max())

def route(dest):
    from .motion_grade import inventory,KEYS,LEADS,AXES,score,GROUPS,save,sha,HERE,write,Path,acceptable
    records,virtual,impulse,scan=inventory(dest)
    data,axes=records[1]
    arms=('base','inside','outside')
    selected={}
    subset={}
    mapped=[]
    for key in KEYS:
        for l in LEADS:
            k=(key,str(l))
            history=[scan[k+(str(i),)] for i in range(16)]
            f=np.array([float(s['average']) for s in history])
            t=float(history[0]['target'])
            use=inside(f,t)
            for a,method in zip(arms,('base','gap' if use else 'base','base' if use else 'gap'),strict=True):
                selected[k+(a,)]=data[k+(method,)]
                for j in AXES:subset[k+(a,j)]=axes[k+(method,j)]
            interp=float(impulse[k+('base',)]['before_force'])
            mapped.append(dict(key=key,lead=l,seed=history[0]['seed'],measured=t,low=min(f),high=max(f),
                inside=int(use),sensitivity=int(inside(f,interp)!=use),other=interp,
                base=selected[k+('base',)]['err'],gap=data[k+('gap',)]['err'],
                inside_deg=selected[k+('inside',)]['err'],outside_deg=selected[k+('outside',)]['err']))
    scores=[]
    means=[]
    for group,keys in GROUPS.items():
        for lead in LEADS:
            s,m=score(group,keys,lead,selected,subset,arms,selected,True)
            scores.extend(s)
            means.extend(m)
    save(dest/'范围.csv',mapped)
    save(dest/'范围汇总.csv',scores)
    save(dest/'范围逐轴.csv',means)
    write(dest/'范围判定.json',dict(known_prior_failures=True,exploration=True,additional_rollouts=0,
        plan=sha(HERE/'可辨识性.md'),calc=sha(Path(__file__)),inside=sum(r['inside'] for r in mapped),
        changed=sum(r['sensitivity'] for r in mapped),tally={a:sum(x['screen'] for x in scores if x['arm']==a)
           for a in arms[1:]},passes=[a for a in arms[1:] if acceptable(scores,a)],changed_default=False))
