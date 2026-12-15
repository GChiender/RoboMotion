"""Final independent scorecard for the base, delayed coarse anchor and conservative finite differences."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv,json,math,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import hold_check as audit
from .hold_check import export,sha,write,read,require,samples,gc,rolling,aggregate,dependencies
from .hold_beacon import MODES
from .hold_guard import PLAN,ROOT

def issues(items):
    counts=Counter(r['verdict'] for r in items)
    tp=counts['valid'];fp=counts['false_accept'];tn=counts['correct_reject'];fn=counts['false_reject']
    refused=counts['protocol_refused']
    require(tp+fp+tn+fn+refused==len(items),'unknown receipt')
    return dict(offered=len(items),accepted=tp+fp,rejected=tn+fn+refused,
       valid_offers=tp+fn,invalid_offers=tn+fp,valid_accepted=tp,correct_refusal=tn,
       protocol_rejected=refused,false_accepted=fp,false_rejected=fn,
       false_over_accepted=fp/(tp+fp) if tp+fp else None,
       rejected_over_valid=fn/(tp+fn) if tp+fn else None,
       false_over_invalid=fp/(fp+tn) if fp+tn else None,
       false_over_refused=fn/(tn+fn+refused) if tn+fn+refused else None)


def envelope(pack,mode):
    t=pack[:,0].astype(int)
    np.testing.assert_array_equal(t,np.arange(-3180,-3180+20*len(t),20))
    np.testing.assert_array_equal(pack[:,5],t)
    np.testing.assert_array_equal(pack[:,6],t-5)
    o=pack[:,1:3]
    avg=50*np.linalg.norm(np.diff(o,axis=0),axis=1)
    extrap=25*np.linalg.norm(3*o[2:]-4*o[1:-1]+o[:-2],axis=1)
    v=rolling(np.r_[np.inf,np.inf,np.maximum(avg[1:],extrap)+math.sqrt(2)*.0001])
    spin=rolling(abs(pack[:,4])+.000005)
    valid=pack[:,16]==0
    good=valid&(t>=-2600)
    np.testing.assert_allclose(pack[good,10],v[good],atol=1e-10,rtol=0)
    np.testing.assert_allclose(pack[good,11],spin[good],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(pack[good,12],((v<=.01)&(spin<=.05))[good])
    require(not pack[~valid,12].any(),'invalid stop')
    visible=~((t>=1200)&(t<1600));occ=(t>=600)&(t<2800)
    np.testing.assert_array_equal(pack[:,7],occ&visible)
    np.testing.assert_array_equal(pack[:,8],visible)
    np.testing.assert_array_equal(pack[:,9],~occ&visible)


def beacon_check(log,pack,why):
    latest=None
    fault=None
    for t,packet,stamp,delta,cause in log:
        if packet and not fault:
            at,x,y=packet
            require(t-at==100 and at%100==0,'anchor cadence')
            i=(at+3180)//20
            require(abs(delta-math.dist((x,y),pack[i,1:3]))<1e-11,'anchor pairing')
            latest=at
            if delta>.02:fault='anchor_disagreement'
        if latest is not None and t-latest>200 and not fault:fault='anchor_stale'
        require(stamp==latest and cause==fault,'anchor latch')
    if fault:require(why==fault,'missed anchor veto')
    if why.startswith('anchor'):require(fault==why,'fabricated veto')


def check_guard(job):
    root,e,scene,mark=job
    group='guard'
    path=root/group/e['trace']
    obs=path.with_suffix('.observer.json')
    require(sha(obs)==e['observer'],'witness log')
    mode=e['kind'];variant=e['variant']
    check=read(obs)
    with patch.object(audit,'check_sensor',envelope if variant=='guard' else audit.check_sensor):
        row,answers,losses=audit.one((root,group,e,scene,mark))
    ticks=check['pulses']
    start=None
    if mode in ('new_force','clearance','handoff'):
        start=3300 if mode=='new_force' else 3000 if mode=='clearance' else check['first_feedback_ms']+20
        force=-27 if mode=='new_force' else 24
        duration=120 if mode=='new_force' else 100
        require(ticks==[[i,force] for i in range(start,start+duration,20)],'force schedule')
    else:require(not ticks,'unexpected impulse')
    for item in [row,*answers,*losses]:
        item.update(scenario=mode,variant=variant,push_ms=start)
    moments=[]
    with np.load(path) as z:
        beacon_check(check['anchor'],z['packet'],row['reason'])
        p=z['plant'];ob=z['packet'][159:]
        ok,v,w=[r[159:] for r in samples(np.vstack([z['warm'],p[:,:13]]))]
        if start:
            lo=max(1,start//20-3)
            hi=min(len(p),lo+64)
            for i in range(lo,hi):
                moments.append(dict(trace=row['trace'],ms=i*20,kind=mode,variant=variant,
                    avg_mm_s=50000*math.dist(ob[i,1:3],ob[i-1,1:3]),actual_mm_s=1000*np.linalg.norm(p[i-1,7:9]),
                    window_mm_s=ob[i,10]*1000,actual_window_mm_s=1000*v[i],
                    stopped=int(ob[i,12]),actual_stop=int(ok[i]),clock_ms=ob[i,14],
                    requalified=int(ob[i,15]),apply=int(start<=i*20<start+duration)))
            exposure=slice(start//20+1,(start+duration+200)//20+1)
            row['stimulus_valid']=int(bool(ok[start//20] and not ok[exposure].all()))
            row['peak_force_mm_s']=float(v[exposure].max()*1000)
        else:
            row['stimulus_valid']=None;row['peak_force_mm_s']=None
    return row,answers,losses,moments


def csv_rows(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def compare(src,old,new):
    a,b=src/old['trace'],src/new['trace']
    require(old['layout']==new['layout'] and old['model']==new['model'] and
            int(old['kd'])==new['kd'] and old['terrain']==new['terrain'],'paired route')
    end=new['push_ms'] or 600
    same=0
    with np.load(a) as x,np.load(b) as y:
        common=min(len(x['plant']),len(y['plant']))
        changed=np.flatnonzero(np.any(x['plant'][:common]!=y['plant'][:common],axis=1))
        same=int(changed[0] if len(changed) else common)
        np.testing.assert_array_equal(x['warm'],y['warm'])
        require(same>=30,'pre-exposure trajectory')
        if new['scenario']=='new_force':require(same*20>=end+120,'new force mismatch')
    held=int(bool(same*20>=end and (not new['push_ms'] or int(old['push_ms'])==new['push_ms'])))
    item={k:new[k] for k in ['model','kd','terrain','layout','scenario','push_ms','stimulus_valid']}
    item['same_prefix_ms']=same*20;item['same_until_event']=held
    for tag,row in [('before_',old),('after_',new)]:
        for k in ['strict','renewed','uninterrupted','rebound','resets','unsafe_start','pause_ticks',
              'false_stop_ticks','measured_stop_ms','stop_ms','release_ms','reason','review_ms',
              'feedback','accepted','false_accept','false_reject','brake_peak_Nm','trace']:
            item[tag+k]=row[k]
    return item


def count_refs(records,receipts):
    sets=[]
    for suffix,selected in records:
        keys={r['trace'] for r in selected}
        cases=[v for v in receipts if v['trace'] in keys]
        require(len(cases)==sum(int(v['feedback']) for v in selected),'feedback count')
        result=issues(cases)
        require(result['accepted']==sum(int(v['accepted']) for v in selected),'acceptance tally')
        sets.append(dict(subset=suffix,trials=len(keys),scheduled=sum(int(v['actions']) for v in selected),**result))
    return sets


def run(root):
    folder=root/'guard'
    labels=read(root/'plan.json')['marks']
    entries=read(folder/'runs.json')
    require(len(entries)==80 and len({e['trace'] for e in entries})==80,'guard coverage')
    layouts={s['id']:s for s in gc.unseen()}
    jobs=[]
    for e in entries:
        d=read((folder/e['trace']).with_suffix('.json'))
        sid=d['layout']
        jobs.append((root,e,layouts[sid],labels[d['terrain']+'_'+sid]))
    rows=[];answers=[];resets=[];moments=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row,f,u,x in pool.map(check_guard,jobs):
            print(row['trace'],row['reason'],row['strict'],row['renewed'],row['false_stop_ticks'],flush=True)
            rows.append(row);answers+=f;resets+=u;moments+=x
    existing=csv_rows(root/'逐圈.csv')
    anchor=csv_rows(root/'beacon/锚点对照.csv')
    old_feedback=csv_rows(root/'逐回执.csv')+csv_rows(root/'beacon/回执.csv')
    menu=[('first128',existing)]
    for group in ['primary','stress','clearance','handoff']:
        for policy in ['once','hold']:
            menu.append((group+'_'+policy,[r for r in existing if r['policy']==policy and
                     (r['group']==group or r['push']==group)]))
    for fault in audit.FAULTS:menu.append(('fault_'+fault,[r for r in existing if r['mode']==fault]))
    for kind in MODES:menu.append(('anchor_'+kind,[r for r in anchor if r['scenario']==kind]))
    groups={};pairs=[]
    for name in ('primary','stress','clearance','handoff','new_force',*MODES):
        for variant in (['guard','no_margin'] if name=='new_force' else ['guard']):
            subset=[r for r in rows if r['variant']==variant and r['scenario']==name]
            tag=variant+'_'+name
            require(len(subset)=={'primary':32,'stress':16,'clearance':4,'handoff':4,'new_force':8}.get(name,2),
                    'case count')
            menu.append((tag,subset))
            groups[tag]=aggregate(subset)
            if name in ('new_force','handoff','clearance'):
                groups[tag]['stimulus_valid']=sum(v['stimulus_valid'] for v in subset)
            if variant=='guard':
                for r in subset:
                    def same(x):
                        return all(str(x[k])==str(r[k]) for k in ['layout','model','terrain','kd'])
                    if name=='new_force':ref=[x for x in rows if same(x) and x['variant']=='no_margin']
                    elif name in MODES:ref=[x for x in anchor if same(x) and x['scenario']==name]
                    else:
                        ref=[x for x in existing if same(x) and x['policy']=='hold' and
                             (x['group']==name or x['push']==name)]
                    require(len(ref)==1,'reference selection')
                    pairs.append(compare(root,ref[0],r))
    menu.append(('guard_all_80',rows))
    counts=count_refs(menu,old_feedback+answers)
    for name,table in [('逐圈',rows),('逐对',pairs),('逐回执',answers),('撤销事件',resets),('扰动逐帧',moments)]:
        export(folder/(name+'.csv'),table)
    export(root/'回执分母.csv',counts)
    write(folder/'汇总.json',dict(groups=groups,total=aggregate(rows),script=sha(Path(__file__)),pairs=len(pairs)))
    print('total',aggregate(rows))


if __name__=='__main__':run(Path(sys.argv[1]))
