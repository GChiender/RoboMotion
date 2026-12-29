"""Recompute fixed-direction intersections under delay perturbations and split-horizon contrasts."""
import math
from itertools import product
from collections import Counter
import numpy as np
from delay_check import CONDITIONS
from timing_pairs import PAIR,assess
from segment_delay import gather,NAMES
from review import BASE,rows,key,select,close,check,finite,compare_dump

SURFACES=('0.5','0.7','0.9')
def signed_values(label,records,ids,nominal):
    group=select(records,PAIR+' mu',[(*k,mu)for k in ids for mu in SURFACES])
    mid={key(r,'case mu'):r for r in rows(BASE/f'delays/mid_{label}.csv')}
    results={}
    for k in ids:
        by=[]
        for mu in SURFACES:
            u=group[(*k,mu)]
            check(u['label']==label and int(u['source_equal'])==(label=='nominal'),'different delay')
            ref,goal,plus,minus=finite(u,'reference goal plus_final minus_final')
            close(ref-goal,float(mid[k[0],mu]['angle_deg']),'wrong contrast reference')
            check(int(u['issue'])==0,'failed paired perturbation, block summary')
            if label=='nominal':
                b=nominal[(*k,mu)]
                close([plus,minus],[float(b['plus_final']),float(b['minus_final'])],'signed controls changed')
            for sign in ('plus','minus'):
                check(not any(finite(u,' '.join(sign+'_'+n for n in ('pre','wheel','clips','issue')))) and u[sign+'_quiet']=='1'and 0<=float(u[sign+'_rate'])<=1.3,'failed commanded motion')
            by.append((ref-goal,plus-goal,minus-goal))
        results[k]=by
    return results

def directions(labels=CONDITIONS):
    records=rows(BASE/'preflight/across_mu.csv')
    ids=[key(r,PAIR)for r in records if r['same_sign_improves_all']=='1']
    check(len(ids)==len(set(ids))==980,'reference axes changed')
    nominal={key(r,PAIR+' mu'):r for r in rows(BASE/'preflight/coupled.csv')}
    groups={}
    for label in labels:
        groups[label]=signed_values(label,rows(BASE/f'timing_pairs/{label}.csv'),ids,nominal)
    detail=[]
    variations={'nominal':labels[:1],'one_ms':labels[:-1],'all':labels}
    for title,group in variations.items():
        for k in ids:
            vals=[item for label in group for item in groups[label][k]]
            d=assess(vals)
            refs=np.array(vals).reshape(-1,3,3)[:,:,0]
            spread=np.max(abs(refs-refs[0]),axis=0)
            v=np.array(vals).reshape(-1,3,3)
            improvements=abs(v[:,:,:1])-abs(v[:,:,1:])
            safe=improvements.min(axis=(0,1))
            by_surf=improvements.min(axis=0)
            beats_delay=int(((by_surf>spread[:,None]).all(axis=0)).any())
            close(max(safe),d['gain_deg'],'gain')
            detail.append(dict(scope=title,case=k[0],mode=k[1],window=k[2],**d,
                better_than_change=beats_delay,min_plus=safe[0],min_minus=safe[1],max_shift=max(spread)))
    def digest(a):
        a=list(a)
        good=[r for r in a if r['any']]
        count=lambda q:len(set(r['case'] for r in q))
        strongest={}
        for r in good:
            strongest[r['case']]=max(r['gain_deg'],strongest.get(r['case'],0.))
        return dict(combinations=len(good),profiles=count(good),stronger_than_shift=count(r for r in a if r['better_than_change']),
            positive=sum(r['positive']for r in good),negative=sum(r['negative']for r in good),
            gain_over_001=count(r for r in good if r['gain_deg']>=.01),
            gain_over_005=count(r for r in good if r['gain_deg']>=.05),
            gain_over_01=count(r for r in good if r['gain_deg']>=.1),
            median_best_floor_deg=float(np.median(list(strongest.values()))) if strongest else None,
            best_floor_deg=max(strongest.values(),default=None))
    summary={}
    for title in variations:
        chosen=[r for r in detail if r['scope']==title]
        summary[title]=digest(chosen)
        summary[title]['by_motion']={mode:digest(r for r in chosen if r['mode']==mode) for mode in sorted(set(r['mode']for r in chosen))}
    check(summary['nominal']['profiles']==161 and summary['nominal']['combinations']==980,'nominal changed')
    check(summary['nominal']['profiles']>=summary['one_ms']['profiles']>=summary['all']['profiles'],'intersection expanded')
    return dict(pairs=len(ids)*len(labels)*3,labels=list(labels),per_scope=summary),detail

def transitions():
    data=rows(BASE/'segments/measurements.csv')
    v=gather(data)
    compare_dump(rows(BASE/'segments/contrasts.csv'),v)
    out={}
    for mu in (*SURFACES,'all','over_1'):
        aa=[r for r in v if mu=='all' or r['mu']==mu or (mu=='over_1' and abs(r['full'])>1.)]
        stats={}
        for k in ['full','prefix_only','active_only','coast_only',*['part_'+n for n in NAMES]]:
            a=np.abs([float(r[k])for r in aa])
            stats[k]=dict(mean=a.mean(),median=np.median(a),p95=np.quantile(a,.95),peak=a.max())
        out[mu]=dict(episodes=len(aa),leading=dict(Counter(r['largest']for r in aa)),absolute=stats)
    return dict(cases=len(data),flags=sum(int(r['issue']) for r in data),groups=out)

def delay_table(summary):
    out=[]
    for label,record in summary.items():
        for mu,detail in record['mid'].items():
            out.append(dict(label=label,mu=mu,**detail))
    return out
