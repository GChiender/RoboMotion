"""Pair on geometry, model and task, never on the final state. Report censored attempts."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from .branch import m,read,csv_out,require

def pair(data,arr):
    lookup={}
    for row in arr:
        key=row['site'],row['model'],row['method']
        bucket=lookup.setdefault(key,{})
        require(row['step'] not in bucket,'duplicate')
        bucket[row['step']]=row
    matches=[];sites=[]
    for a,b in zip(data[::2],data[1::2],strict=True):
        s,d=a['site'],a['model']
        require(a['method']=='base' and b['method']=='policy' and
            all(a[k]==b[k] for k in ['site','model','cohort','tasks','shape','layout']),'unmatched')
        row={k:a[k] for k in ['site','layout','model','cohort','shape','tasks']}
        row['delta']=int(b['strict'])-int(a['strict'])
        row['unchanged']=int(b['trace']==a['trace'])
        for arm in (a,b):
            for k in ['reason','strict','steps','signed','end_ms','home_mm','distance_m','clearance_m','trace','path']:
                row[arm['method']+'_'+k]=arm[k]
        for k in ('first_change_ms','changes','choices','selected','peak_yaw_deg'):row[k]=b[k]
        x,y=(lookup.get((s,d,arm),{}) for arm in ['base','policy'])
        common=sorted(x.keys()&y.keys(),key=int)
        row.update(paired=len(common),only_base=len(x)-len(common),only_policy=len(y)-len(common))
        for i in common:
            p,q=x[i],y[i]
            require(all(p[k]==q[k] for k in ('station','inspect')),'station')
            result=dict(site=s,model=d,cohort=a['cohort'],step=i,station=p['station'],inspect=p['inspect'],
                baseline=p['accepted'],policy=q['accepted'],both=int(p['accepted']==q['accepted']=='1'),
                complete_pair=int(a['strict']==b['strict']=='1'))
            for arm,z in [('base',p),('policy',q)]:
                for k in ('physical_error_deg','after_zero_deg','margin_deg','margin_mm','late_ticks','estimate_mm'):
                    result[arm+'_'+k]=float(z[k])
            result.update(delta_abs_deg=abs(float(q['physical_error_deg']))-abs(float(p['physical_error_deg'])))
            matches.append(result)
        sites.append(row)
    return sites,matches

def summarize(sites,matches):
    rows=[]
    for model,batch in [('sr9','all'),('sr9','train'),('sr9','diagnostic'),('sr9','regression'),
                        ('sr9','novel'),('fit1','all')]:
        chosen=[a for a in sites if a['model']==model and batch in ('all',a['cohort'])]
        keys={a['site'] for a in chosen}
        require(len(chosen)==len(keys),'duplicate')
        pairs=[r for r in matches if r['site'] in keys and r['model']==model]
        for metric in ['observed','navigated','complete']:
            group=[v for v in pairs if metric=='observed' or
                (metric=='navigated' and v['inspect']=='0') or (metric=='complete' and v['complete_pair'])]
            doc=dict(model=model,cohort=batch,scope=metric,layouts=len(keys),paired=len(group),
               rescued=sum(v['delta']>0 for v in chosen),lost=sum(v['delta']<0 for v in chosen),
               identical=sum(v['unchanged'] for v in chosen),unpaired_base=sum(v['only_base'] for v in chosen),
               unpaired_policy=sum(v['only_policy'] for v in chosen))
            for arm in ('base','policy'):
                yaw=np.array([z[arm+'_physical_error_deg'] for z in group])
                for k in ('strict','signed','steps'):doc[arm+'_'+k]=sum(int(a[arm+'_'+k]) for a in chosen)
                for k,f in [('mae',np.mean),('p95',lambda x:np.percentile(x,95)),('worst',np.max),
                     ('rmse',lambda x:np.sqrt(np.mean(x*x)))]:doc[arm+'_'+k]=float(f(abs(yaw)))
            effects=np.array([np.mean([z['delta_abs_deg'] for z in group if z['site']==s]) for s in sorted(keys)
                if any(z['site']==s for z in group)])
            means=np.random.default_rng(1212).choice(effects,(3000,len(effects))).mean(1)
            doc.update(support=len(effects),map_delta=effects.mean(),p025=np.percentile(means,2.5),p975=np.percentile(means,97.5))
            rows.append(doc)
    return rows

def main(src,out):
    data,arr=[read(src/(k+'.csv')) for k in ('任务','到位')]
    paired,matched=pair(data,arr)
    scores=summarize(paired,matched)
    for report in scores:
        if report['scope']=='observed':
            print(report['model'],report['cohort'],report['paired'],*[round(report[f],5) for f in
              ('base_strict','policy_strict','base_mae','policy_mae','base_p95','policy_p95','map_delta','p025','p975')])
    require(len(paired)==106 and len({r['shape'] for r in paired})==100,'design')
    out.mkdir()
    for name,rows in [('逐图',paired),('同点',matched),('汇总',scores)]:csv_out(out/(name+'.csv'),rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
