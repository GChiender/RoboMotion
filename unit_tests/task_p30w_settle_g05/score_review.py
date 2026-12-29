"""Read-only recomputation of nominal and delayed G05 direction results, no holdout access."""
from collections import Counter,defaultdict
from itertools import product
import math
import numpy as np
from objective import compare_directions,PARTS,jobs,DRIFT
from crosscheck import signed,aggregate,summarize,eligible,CONDITIONS,SURFACES,COMBO
from review import BASE, check, rows, select, compare_dump, compare,finite,close,key

def inspect_scope(q):
    support=summarize(q)
    conflict=[r for r in q if int(r['angle']) and not int(r['better_return'])]
    dominant=Counter(min(PARTS,key=lambda k:float(r[k+'_gain']))for r in conflict)
    return dict(signed=len(q),metrics=support,angular_only=len(conflict),largest_undiscounted_penalty=dict(dominant),
                return_only=sum(int(r['better_return'])and not int(r['angle']) for r in q),
                both_strictly_worse=sum(float(r['return_gain'])< -DRIFT and float(r['angle_gain'])< -DRIFT for r in q))

def verify():
    source=BASE/'objective'
    runs=rows(source/'runs.csv')
    nominal=compare_directions(runs)
    compare_dump(rows(source/'changes.csv'),nominal)
    lookup={key(r,'case mu mode window sign'):r for r in runs}
    for r,tests in jobs():
        i,mu=key(r,'case mu')
        base=lookup[i,mu,'none','none','0']
        for k in ('total','stop_cost','reset','trajectory','terminal','discounted_return'):
            close(float(base[k]),float(r[k]),k)
        compare(base,goal=float(r['area_deg']),final=float(r['final_deg']))
        for (m,b),t in tests.items():
            for s,prefix in [('1','plus_'),('-1','minus_')]:
                item=lookup[i,mu,m,b,s]
                compare(item,final=float(t[prefix+'final']),tilt=float(t[prefix+'tilt_deg']),peak_xy=float(t[prefix+'xy']))
    split={}
    groups=[]
    for mu in SURFACES:
        v=[r for r in nominal if r['mu']==mu]
        groups.append(v)
        split[mu]=inspect_scope(v)
    split['all']=inspect_scope(nominal)
    combined=aggregate(groups)
    check(len(nominal)==18000 and len(combined)==6000,'objective candidates')
    base=summarize(combined)
    check(base['joint']['profiles']==137 and base['strict']['profiles']==64,'objective coverage')
    return dict(runs=len(runs),results=split,common_sign=base),combined

def validate(r):
    check(not any(finite(r,'pre wheel clips issue'))and r['quiet']=='1' and 0<=float(r['peak_rate'])<=1.3,'invalid rollout')
    terms=finite(r,' '.join(PARTS))
    total,dr,final,goal,peak,xy,tilt=finite(r,'total discounted_return final goal peak_error peak_xy tilt')
    check(min(terms+[peak,xy,tilt])>=0 and -total-1e-10<=dr<=0,'bad cost sign')
    close(sum(terms),total,'reconstructed cost')
    close(float(r['terminal']),((final-goal)/goal)**2,'terminal angle')
    return final-goal

def inspect_cross(nominal,folder=BASE/'cross'):
    plan=eligible()
    registry={}
    count=references=0
    for label,jobs_to_run in plan.items():
        ids=[];data=rows(folder/f'{label}.csv')
        for _,r,_,arms in jobs_to_run:
            ids.extend([(r['case'],r['mu'],*v[:3]) for v in [('none','none',0),*arms]])
        table=select(data,'case mu mode window sign',ids)
        g=defaultdict(list)
        for name,b,total,arms in jobs_to_run:
            i,mu=key(b,'case mu')
            z=table[i,mu,'none','none','0']
            base_error=validate(z)
            references+=1
            check(label==name==z['label'],'delayed baseline label')
            close(base_error,float(b['angle_deg']),'wrong baseline')
            close(float(z['total'])-total,float(b['delta_cost']),'wrong base cost')
            for m,w,s,expect in arms:
                a=table[i,mu,m,w,str(s)]
                err=validate(a)
                check(label==a['label'] and a['goal']==z['goal'],'label or goal')
                close(float(a['final']),expect,'wrong action angle')
                check(abs(base_error)-abs(err)>DRIFT,'extra candidate')
                def gain(n):return float(z[n])-float(a[n])
                g[mu].append(dict(case=i,mode=m,window=w,sign=s,angle_gain=abs(base_error)-abs(err),
                     return_gain=-gain('discounted_return'),peak_gain=gain('peak_error'),xy_gain=gain('peak_xy'),tilt_gain=gain('tilt')))
                count+=1
        check(set(g)==set(SURFACES),'missing perturbation')
        registry[label]=aggregate([g[mu]for mu in SURFACES])
    summary={};details=[]
    for scope,labels in [('one_ms',CONDITIONS[1:-1]),('all',CONDITIONS[1:])]:
        keep={signed(r) for r in registry[labels[-1]]}
        chosen=[nominal,*[registry[k]for k in labels]]
        intersection=aggregate([[r for r in a if signed(r)in keep]for a in chosen])
        check(len(intersection)==len(keep) and all(r['angle']for r in intersection),'intersection')
        summary[scope]=dict(eligible_signed=len(keep),**{k:t for k,t in summarize(intersection).items()if k in ('joint','strict')})
        details.extend(dict(scope=scope,**r)for r in intersection)
    check(summary['all']['joint']['profiles']<=summary['one_ms']['joint']['profiles']<=137,'nested timing comparison')
    return dict(contrasts=count,references=references,results=summary),details
