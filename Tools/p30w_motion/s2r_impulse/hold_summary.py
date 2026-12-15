"""All aggregates treat each clip and each wheel equally."""
from collections import defaultdict
from statistics import mean
from math import sqrt


def overview(rows,active,localized,moments,names):
    measures=[]
    shares=[]
    subgroups=defaultdict(list)
    truth={(r['clip'],r['axis']):r['hit'] for r in rows if r['source']=='board'}
    if len(truth)!=32:raise ValueError('missing measured wheels')
    def entry(keys,items):
        src,dim,mask,scope=keys
        local=[r for r in moments if r['source']==src and (
            (scope=='all' and mask==(15 if src=='SR9' else 7) and r['isolated']==('none' if dim==3 else 'all')) or
            (scope=='cut' and r['isolated']==r['axis']) or
            (scope=='other' and r['isolated'] not in ['none','all',r['axis']]))]
        if len(items)!=(96 if scope=='other' else 32) or (local and len(local)!=len(items)):
            raise ValueError('unbalanced contrasts')
        def rms(records,key):
            return sqrt(mean(r[key]**2 for r in records)) if records else None
        matches=[(r['hit'],truth[r['clip'],r['axis']]) for r in items]
        return dict(source=src,dim=dim,mask=mask,scope=scope,n=len(items),
            hits=sum(a for a,b in matches),only_sim=sum(a and not b for a,b in matches),
            only_board=sum(b and not a for a,b in matches),both=sum(a*b for a,b in matches),
            robust=sum(r['robust'] for r in items),possible=sum(r['possible'] for r in items),
            speed_rms=rms(items,'rms'),error_rms=rms(items,'rmse'),
            tangent_rms=rms(local,'tangent_rms'),normal_rms=rms(local,'normal_rms'),
            motor_rms=rms(local,'motor_rms'))
    for r in rows:subgroups[r['source'],r['dim'],r['mask'],'all'].append(r)
    for r in localized:
        tag='cut' if r['isolated']==r['axis'] else 'other'
        subgroups[r['source'],None,15 if r['source']=='SR9' else 7,tag].append(r)
    for key,values in subgroups.items():measures.append(entry(key,values))
    for src in ['SR9','relative']:
        for clip in ('all',*names):
            group=[r for r in active if r['source']==src and r['dim']==3 and clip in ('all',r['clip'])]
            if len(group)!=(32 if clip=='all' else 4):raise ValueError('missing attribution')
            delta=mean(r['all_on']-r['zero'] for r in group)
            if delta<=0:raise ValueError('nonpositive contrast')
            parts={k:100*mean(float(r[k] or 0) for r in group)/delta for k in ['hip','thigh','calf','wheel_ff']}
            if abs(sum(parts.values())-100)>1.e-8:raise ValueError('share closure')
            shares.append(dict(source=src,clip=clip,delta=delta,largest=max(parts,key=parts.get),
                            **{k+'_pct':v if src=='SR9' or k!='wheel_ff' else None for k,v in parts.items()}))
    return measures,shares
