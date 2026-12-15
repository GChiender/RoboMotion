"""Merge original, rerun and unseen-layout results, retaining negative evidence."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from s2r_sweep.verdict import gate,metrics
from .proof import HERE,OLD,PLANS,read,sha,load,save,require
from .maps import SITES


def paired(before,after):
    fields=('site','plan','kind','provider','arm','slot','reference','phase','speed','side')
    if any(before[k]!=after[k] for k in fields):raise ValueError('mismatched trials')
    return int(after['chosen'])-int(before['chosen'])


def analyze(record,trial,folder,act):
    r=record
    path=folder/r['source']
    require(sha(path)==r['trace'],'audit')
    doc=load(path.with_name('review.json'))
    require(doc['reason']==r['reason'],'status')
    checks=[x for x in doc['geometry'] if x['result'].get('reason') in ('outside_arrival','ok') or x['result']['allow']]
    pads=[5-g['result']['error_deg']-g['result']['yaw_pad_deg'] for g in checks if 'yaw_pad_deg' in g['result']]
    linear=[1000*(.08-g['result']['error_m']-g['result']['position_pad_m']) for g in checks if 'position_pad_m' in g['result']]
    for x in checks:
        z=x['result']
        if z['reason']=='outside_arrival':
            require(not z['allow'] and (z['error_m']+z['position_pad_m']>.08 or z['error_deg']+z['yaw_pad_deg']>5.),'arrival')
    prefixes=('plan','site','kind','provider','phase','trace','reason','strict','chosen','signed','usable','docked','swept',
        'overlap_ms','high_ms','intersect','episodes','heading_deg','home_mm','end_ms','length_m','fixed_m','peak_tilt')
    src=(folder/Path(r['source'])).relative_to(trial)
    return dict(**{k:r[k] for k in prefixes},source=src.as_posix(),device=0,
        first_tick=act['first'],triggers=act['triggers'],heading_margin=min(pads,default=None),
        distance_margin=min(linear,default=None),last_request=doc['events'][-1]['requested']+1)


def merge(h,q,out):
    # h is the original evidence directory, q can be an independently rescored temporary tree.
    original={(r['plan'],r['site'],r['kind']):r for name in PLANS.values() for r in read(OLD/(name+'核验')/'任务.csv')}
    screening={(r['plan'],r['site'],r['kind']):r for r in read(q/'筛查/筛查.csv')}
    require(len(original)==len(screening)==256,'references')
    key=lambda r:(r['plan'],r['site'],r['kind'])
    pins={};before={};scored=[];details=[];pairs=[]
    for strategy,group,folder,scores,phase in (
        ('pulse','回放','standard','核验','逐拍'),('pulse','回放','buffer','核验','逐拍'),
        ('straight','新图','straight','核验','逐拍'),('pulse','新图','pulse','核验','逐拍'),
        ('predict','提前','standard','早核','预测'),('predict','提前','buffer','早核','预测'),
        ('predict','提前','new','早核','预测')):
        blocks=read(q/scores/folder/'任务.csv')
        evidence={(r['site'],r['kind']):r for r in read(q/phase/'逐项.csv') if r['batch']==folder}
        require(len(evidence)==len(blocks),'population')
        for r in blocks:
            ev=evidence[r['site'],r['kind']]
            require(ev['trace']==r['trace'],'actuation')
            data=analyze(r,h,h/group,ev)
            data.update(strategy=strategy,rerun=1)
            scored.append(data)
            token=key(r)
            if strategy=='straight':before[token]=r
            if strategy=='pulse' and group=='回放':pins[token]=r
            if strategy!='straight':
                base=(before if r['plan']=='new' else original)[token]
                changed=paired(base,r)
                pairs.append(dict(plan=r['plan'],site=r['site'],kind=r['kind'],phase=r['phase'],strategy=strategy,
                    old_trace=base['trace'],trace=r['trace'],old_reason=base['reason'],new_reason=r['reason'],
                    triggered=int(int(ev['first'])>=0),gain=changed,
                    returned=int(r['strict'])-int(base['strict']),extra_ms=int(r['end_ms'])-int(base['end_ms']),
                    old_pass=int(base['chosen']),new_pass=int(r['chosen'])))
    require(len(scored)==170 and len(pairs)==138 and len(pins)==48 and len(before)==32,'comparison')
    for token,ref in original.items():
        r=pins.get(token,ref)
        marker=screening[token]
        require(marker['trace']==ref['trace'] and (token in pins or int(marker['trigger'])==-1),'missing response')
        if int(marker['trigger'])<0:require(r['trace']==ref['trace'],'identity')
        if r['phase']=='unmarked':
            for f in ('appearance_ms','entry_ms','deny_ms','zero_ms','stable_ms','overlap_ms','episodes','high_ms'):
                require(r[f]==ref[f],'changed onset')
        details.append(dict(plan=r['plan'],site=r['site'],kind=r['kind'],phase=r['phase'],provider=r['provider'],
            rerun=int(token in pins),decision_changed=int(r['chosen'])-int(ref['chosen']),reference=ref['trace'],
            trace=r['trace'],source=('视觉/余转与预警01/回放/' if token in pins else '视觉/起点与转向01/')+r['source'],
            strict=r['strict'],signed=r['signed'],chosen=r['chosen'],reason=r['reason'],device=0))
    routes=[]
    for s in sorted(set(r['site'] for r in details)):
        cases=[x for x in details if x['site']==s and x['plan']=='buffer']
        decision=gate(cases)
        routes.append(dict(site=s,tests=len(cases),approved=int(decision=='OFFLINE_ONLY'),decision=decision,
            device=0,passed=sum(int(x['chosen']) for x in cases)))
    for s in SITES:
        group=[x for x in scored if x['site']==s]
        require(len(group)==3 and all(r['phase']=='empty' for r in group),'fresh')
        routes.append(dict(site=s,tests=len(group),approved=0,decision='EMPTY_ONLY',device=0,
             passed=sum(int(r['chosen']) for r in group)))
    groups=[]
    for tag,rows in [('original',list(original.values())),('limited',[pins.get(k,r) for k,r in original.items()]),
            ('explore',[r for r in scored if r['strategy']=='predict' and r['plan']!='new'])]+[
            ('fresh_'+mode,[r for r in scored if r['plan']=='new' and r['strategy']==mode]) for mode in ('straight','pulse','predict')]:
        for segment in ['all','empty','lane','unmarked']:
            batch=[r for r in rows if segment=='all' or r['phase']==segment]
            if not batch:continue
            total=lambda k:sum(int(r[k]) for r in batch)
            count=Counter(r['reason'] for r in batch)
            groups.append(dict(treatment=tag,phase=segment,runs=len(batch),returned=total('strict'),passed=total('chosen'),
                signed=total('signed'),episodes=total('episodes'),overlap=sum(float(r['overlap_ms'])>0 for r in batch),
                arrival=count['geometry_outside_arrival'],rotation=count['drift_rotation'],intersect=total('intersect'),
                static_min=min(float(r['fixed_m']) for r in batch),duration_ms=sum(int(r['end_ms']) for r in batch)))
    out.mkdir()
    for name,data in [('分组',groups),('调度',routes),('积分',scored),('配对',pairs),('全组',details)]:save(out,name,data)
    for g in groups:
        if g['phase']=='all':print(g)


if __name__=='__main__':merge(*map(Path,sys.argv[1:4]))
