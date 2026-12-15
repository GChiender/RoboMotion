"""Read-only verification of continuously integrated recovery trials and transaction lineage."""
import json
from pathlib import Path
import sys
import math
import random
from collections import Counter

import numpy as np
from s2r_rgb.inputs import sha, write, require
from s2r_rgb.catalog import distance
from s2r_rgb.unseen import unseen
from s2r_transfer.pose_check import receipt, export
from s2r_transfer.pose_drift_check import planar, normalize, compare


def check_order(events,replies,total):
    starts=[v for v in events if v['status']=='ACCEPTED']
    require(len(set(v['action_id'] for v in starts))==len(starts),'replayed id')
    count=0
    for reply in replies:
        if not reply['accepted']:
            continue
        active=[v for v in starts if v['ms']<reply['ms']]
        require(active and count<total and active[-1]['index']==count==reply['index']
                and active[-1]['action_id']==reply['id'],'stale or skipped action')
        count+=1
    return count


def archive_match(folder, prior, base, sid, data):
    mode=folder.name
    src=prior/'long60'/mode/sid
    prev=base[(mode,sid)]
    for key,suffix in [('decision','.json'),('trajectory','.npz')]:
        require(sha(src.with_suffix(suffix))==prev[key],'prior hash')
    old=json.loads(src.with_suffix('.json').read_text())
    require(data['tasks']==old['tasks'],'task reordering')
    for a,b in zip(old['events'],data['events']):
        require(all(b[k]==v for k,v in a.items()),'changed prior event')
    require(len(data['events'])>=len(old['events']),'shorter trajectory')
    require(data['feedback'][:len(old['feedback'])]==old['feedback'],'changed prior feedback')
    with np.load(src.with_suffix('.npz')) as fixed,np.load(folder/f'{sid}.npz') as actual:
        require(set(fixed.files)==set(actual.files),'schema')
        for name in fixed.files:
            a,b=fixed[name],actual[name]
            require(np.array_equal(a,b[:len(a)]),'prior '+name)
    return old['events'][-1]['ms']


def verify_reference(doc,scene,warm,state,raw,est):
    true=planar(np.vstack((warm,state[:,:7])))
    delayed=true[73:73+len(est)]
    tick=np.arange(len(raw))
    compare(planar(raw),delayed+(1.+tick[:,None]/13500)*doc['sign']*np.array([.04,-.03,math.radians(2)]))
    received={int(i):r for i,r in doc['received'].items()}
    used={int(i):r for i,r in doc['used'].items()}
    seed=20261212+int(scene['id'][1:])
    fixed=random.Random(seed)
    additional=random.Random(seed+200000)
    refs={}
    for k in sorted(set(range(3000,len(est),3000))|({15050} if len(est)>15050 else set())):
        generator=additional if k==15050 else fixed
        angle=generator.uniform(-math.pi,math.pi)
        err=np.array([.01*math.cos(angle),.01*math.sin(angle),math.radians(generator.uniform(-.35,.35))])
        if k in (6000,9000,12000) or (doc['case']=='missing' and k>=15000):
            continue
        if doc['case']=='bad' and k==15050:
            err[0]+=.25
        refs[k]=delayed[k]+err
    require(set(refs)==set(received),'packet loss')
    for k,x in refs.items():
        np.testing.assert_allclose(x[:2],received[k][:2],rtol=0,atol=1e-10)
        require(abs(math.remainder(x[2]-received[k][2],math.tau))<1e-10,'heading packet')
    eligible={k:v for k,v in received.items() if k==3000 or
              (k>=15050 and doc['case'] not in ('bad','missing'))}
    require(eligible==used,'wrong reference applied')
    compare(planar(est),normalize(raw,scene['start'],used))
    return used


def verify_order(doc,est):
    log,info=doc['events'],doc['recovery']
    fault=log[600]
    require(fault['ms']==120000 and fault['status']=='REVIEW' and not fault['permit'] and
            fault['reason']=='lost_pose_ok' and fault['action_id']==info['old'],'timeout')
    resumed=info.get('replan_ms')
    before=[v for v in log if v['ms']>=120000 and (not resumed or v['ms']<resumed)]
    require(all(not r['permit'] and r['status'] in ('REVIEW','CANCELLED') and
                not r['complete'] and r['index']==info['index'] for r in before),'untrusted motion')
    accepted=check_order(log,doc['feedback'],len(doc['tasks']))
    require(accepted==doc['result']['accepted'],'accepted count')
    require(not any(f['accepted'] and f['id']==info['old'] for f in doc['feedback']),'old signed')
    require(not any(f['accepted'] and f['ms']>=120000 and
                    (not resumed or f['ms']<=resumed) for f in doc['feedback']),'held receipt')
    if resumed:
        require(doc['case']=='confirmed' and doc['pair_valid'],'no authority')
        token=info['operator_simulated']
        require(token==[info['old'],info['index'],301000,info['cancel_ms']],'confirmation binding')
        require(info['cancel_ms']>=303200 and info['cancel_ms']-info['clear_since']>=2000,'clear window')
        required=[v for v in log if info['clear_since']<=v['ms']<=resumed]
        require(all(v['route_ok'] and v['stop'] and v['signal']['visible'] and
                    not v['signal']['person'] and v['signal']['clearance_confirmed'] for v in required),
                'clear signal')
        require(before[-2]['operator']=='cancel' and before[-1]['operator']=='reconcile'
                and before[-1]['status']=='CANCELLED' and before[-1]['ms']==resumed-200,'not cancelled')
        require(info['cancelled_feedback']['action_id']==info['old'] and
                not info['cancelled_feedback']['success'],'fake completion')
        follow=log[resumed//200:]
        require(follow[0]['status']=='QUEUED' and not follow[0]['permit'] and
                follow[1]['status']=='ACCEPTED' and follow[1]['index']==info['index']
                and ':P30W:2:0:0' in follow[1]['action_id'],'stale next action')
        require(all(not v['permit'] or (v['reference_ok'] and ':P30W:2:' in v['action_id'])
                    for v in follow),'stale follow-up')
    elif doc['case']!='confirmed':
        require(not any(v['operator'] for v in log) and not doc['result']['complete'],'negative resumed')
    return resumed


def inspect(scene,entry,root,prior,base):
    key=entry['layout']
    folder=root/entry['folder']
    path=folder/key
    for k,ext in [('trajectory','.npz'),('decision','.json')]:
        require(sha(path.with_suffix(ext))==entry[k],'record changed')
    doc=json.loads(path.with_suffix('.json').read_text())
    prior_ms=archive_match(folder,prior,base,key,doc)
    events,tasks,r=doc['events'],doc['tasks'],doc['result']
    require(doc['case']==entry['case'] and doc['sign']==entry['sign'],'wrong trial')
    with np.load(path.with_suffix('.npz')) as z:
        require(all(np.isfinite(z[k]).all() for k in z.files if k!='axis'),'non-finite')
        p,warm,est,req,cmd=[z[k] for k in ('plant','warm_pose','estimate','requested','command')]
        n=len(p)
        require(z['mit'].shape==(n,16,6) and len(set(z['axis']))==16 and p.shape==(n,45)
                and est.shape==(n+1,7),'incomplete')
        used=verify_reference(doc,scene,warm,p,z['raw'],est)
    resume=verify_order(doc,est)
    require([v['ms'] for v in events]==list(range(0,n*20+1,200)),'timing')
    clock=0
    for i,v in enumerate(events):
        if i*10 in used:
            clock=v['ms']
        age=v['ms']-clock
        require(v['reference_age_ms']==age and v['reference_ok']==(age<60000),'stale packet')
        if not v['permit'] or v['truth'] or age>=60000:
            require(not v['permit'] and not req[i*10:i*10+10].any(),'motion interlock')
    targets=np.array([scene['start']]+[t[1] for t in tasks])
    idx=np.repeat([v['index'] for v in events],10)[:n]
    xy=np.vstack((warm[-1,:2],p[:,:2]))
    dev=distance(xy[:-1],targets[idx],targets[idx+1])
    gaps=np.minimum(xy,scene['size']-xy).min(axis=1)
    for a,b,c,d,_ in scene['boxes']:
        gaps=np.minimum(gaps,np.linalg.norm(np.maximum(np.maximum([a,b]-xy,xy-[c,d]),0.),axis=1))
    hits=np.flatnonzero((dev>.12)|(gaps[:-1]<.67))
    require(r['trip_ms']==(20*int(hits[0]) if len(hits) else None),'guard mismatch')
    if resume:
        np.testing.assert_array_equal(est[resume//20,:2],doc['recovery']['from_pose'])
    stop=next(v['ms'] for v in events[600:] if v['stop'])
    end=resume//20 if resume else n
    require(not np.any(cmd[stop//20:end]),'post-stop command')
    slip=np.linalg.norm(xy[stop//20:end+1]-xy[stop//20],axis=1).max()
    active=np.flatnonzero(np.any(cmd[end:],axis=1))
    first=(int(active[0])+end)*20 if len(active) else None
    rows=[]
    for raw in doc['feedback']:
        if raw['accepted']:
            values=receipt(raw,tasks,p,est)
            rows.append(dict(layout=key,case=doc['case'],sign=doc['sign'],action_id=raw['id'],
                             revision=2 if resume and raw['ms']>resume else 1,**values))
        else:
            require(raw['ms']==120000 and raw['id']==doc['recovery']['old'],'wrong denial')
    accepted2=[v for v in rows if v['revision']==2]
    if resume:
        require(accepted2[0]['index']==doc['recovery']['index'] and
                accepted2[0]['ms']>=resume+1700,'stale cursor')
    false=sum(v['status']!='valid' for v in rows)
    good=bool(r['estimated_pass'] and len(rows)==len(tasks) and not len(hits) and not false and
              r['complete'] and r['wheels']==4 and not r['contact_issue'] and r['collision'] is None
              and r['min_person_gap_m']>0 and r['stop_ms']<=2200 and r['resume_after_clear_ms']>=2000)
    summary=dict(layout=key,case=doc['case'],sign=doc['sign'],prior_ms=prior_ms,
        sim_s=r['sim_s'],truth_pass=int(good),complete=int(r['complete']),reason=r['reason'],
        fault_index=doc['recovery']['index'],stop_after_ms=stop-120000,
        still_excursion_mm=1000*float(slip),packet_pair=int(doc['pair_valid']),replan_ms=resume,
        first_cmd_ms=first,first_new_receipt_ms=accepted2[0]['ms'] if accepted2 else None,
        travelled_after_m=float(np.linalg.norm(np.diff(xy[end:],axis=0),axis=1).sum()),
        tasks=len(tasks),accepted=len(rows),accepted_v2=len(accepted2),
        old_refused=len(doc['feedback'])-len(rows),false_accept=false,checks=r['checks'],
        worst_true_mm=max(v['true_mm'] for v in rows),worst_true_deg=max(v['true_deg'] for v in rows),
        worst_true_mps=max(v['velocity'] for v in rows),worst_true_radps=max(v['omega'] for v in rows),
        peak_path_mm=1000*float(dev.max()),minimum_gap_m=float(gaps.min()),collision=r['collision'],
        minimum_person_m=r['min_person_gap_m'],guard_ms=r['trip_ms'])
    return summary,rows


def main(root,dest):
    plan=json.loads((root/'plan.json').read_text())
    prior=Path(plan['prior'])
    require(plan['prior_runs']==sha(prior/'runs.json'),'originals')
    for name,digest in plan['code'].items():
        require(sha(Path(name))==digest,'frozen source')
    base={(v['mode'],v['id']):v for v in json.loads((prior/'runs.json').read_text()) if v['policy']=='long60'}
    items=json.loads((root/'runs.json').read_text())
    require([[v['layout'],v['case'],v['sign']] for v in items]==plan['jobs'],'trial set')
    maps={s['id']:s for s in unseen()}
    laps,checks=[],[]
    for row in items:
        q,points=inspect(maps[row['layout']],row,root,prior,base)
        laps.append(q)
        checks.extend(points)
        print(q['layout'],q['case'],q['sign'],q['truth_pass'],q['false_accept'],q['first_cmd_ms'],flush=True)
    dest.mkdir(exist_ok=True)
    export(dest/'laps.csv',laps)
    export(dest/'receipts.csv',checks)
    write(dest/'audit.json',dict(auditor=sha(Path(__file__)),plan=sha(root/'plan.json'),
          runs=sha(root/'runs.json'),laps=laps))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
