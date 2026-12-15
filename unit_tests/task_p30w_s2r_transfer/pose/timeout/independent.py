"""Static replay only, with no imports from navigation, simulation or monitor code."""
from pathlib import Path
from hashlib import sha256
import math
import json
import sys
import csv

import numpy as np

DEFAULTS={'normal60':('normal',60000), 'single120':('single',120000),
          'every2120':('every2',120000), 'long60':('long',60000), 'long120':('long',120000)}


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def deadline(refs,limit,duration):
    last=0
    for delivery in sorted(refs):
        if delivery>duration:
            break
        if delivery-last>limit:
            return last+limit
        last=delivery
    return last+limit if last+limit<=duration else None


def braking(p,u,v,t):
    j=t//20
    check(not np.any(v[j:]),'target after timeout')
    before=u[j-1:-1]
    np.testing.assert_allclose(u[j:],before+np.clip(-before,[-.02,-.02,-.04],[.02,.02,.04]),rtol=0,atol=1e-14)
    nonzero=np.flatnonzero(np.any(u[j:]!=0,axis=1))
    off=int(nonzero[-1]+1) if len(nonzero) else 0
    check(j+off<len(u),'command did not settle')
    tail=p[j-1:]
    speed=np.linalg.norm(tail[:,7:9],axis=1)
    rate=np.abs(tail[:,12])
    # Sample j-1 is available at timeout t. The previous 500 ms count if the robot was stopped.
    pre=p[j-25:]
    over=(np.linalg.norm(pre[:,7:9],axis=1)>.01)|(np.abs(pre[:,12])>.05)
    last=np.flatnonzero(over)
    settle=int(last[-1]+1)*20 if len(last) else 0
    check(settle<=20*(len(p)-j),'not stopped for last 500 ms')
    diff=np.diff(tail[:,:2],axis=0)
    radius=np.linalg.norm(tail[:,:2]-tail[0,:2],axis=1)
    return dict(v0_mps=float(speed[0]),w0_rps=float(rate[0]),zero_ms=20*off,stable_ms=settle,
                observation_ms=20*(len(p)-j),peak_speed_mps=float(speed.max()),
                peak_decel_mps2=float(max(0,-np.diff(speed).min()/.02)),
                peak_yaw_decel_rps2=float(max(0,-np.diff(rate).min()/.02)),
                max_offset_mm=float(1000*radius.max()),final_offset_mm=float(1000*radius[-1]),
                arc_mm=float(1000*np.linalg.norm(diff,axis=1).sum()))


def load(path):
    return json.loads(path.read_text())


def confirm(path,baseline,meta,origin,scene):
    policy,mode,sid=meta['policy'],meta['mode'],meta['id']
    schedule,limit=DEFAULTS[policy]
    for label,ext in [('trajectory','.npz'),('decision','.json')]:
        for file,desc in [(path,meta),(baseline,origin)]:
            check(digest(file.with_suffix(ext))==desc[label],'digest '+str(file))
    doc=load(path.with_suffix('.json'))
    old=load(baseline.with_suffix('.json'))
    r=doc['result']
    events=doc['events']
    end=events[-1]['ms']
    refs={int(k)*20:v for k,v in meta['references'].items()}
    expected=[t for t in range(60000,end+1,60000)
              if schedule=='normal' or (schedule=='long' and (t==60000 or t>=300000))
              or (schedule=='single' and t!=180000) or (schedule=='every2' and t%120000==0)]
    check(sorted(refs)==expected,'received schedule')
    when=deadline(expected,limit,end)
    check(when==meta['trip']=={'long60':120000,'long120':180000}.get(policy),'first expire')
    cutoff=end+1 if when is None else when
    check(refs=={int(t)*20:v for t,v in origin['references'].items() if int(t)*20<cutoff}, 'packets')
    check([v['ms'] for v in events]==list(range(0,end+1,200)),'event clock')
    check(doc['tasks']==old['tasks'],'route')
    for i,event in enumerate(events):
        now=event['ms']
        age=now-max([0]+[k for k in expected if k<=now])
        check(event['reference_age_ms']==age and event['reference_ok']==(now<cutoff),'latch')
        if now<cutoff:
            check(all(event[k]==val for k,val in old['events'][i].items()), 'before decisions')
        else:
            check(event['status']=='REVIEW' and event['reason']=='lost_pose_ok' and
                  not event['permit'] and not event['complete'] and 'STOP' in event['effects'],'continued')
    check([v for v in doc['feedback'] if v['ms']<cutoff]==
          [v for v in old['feedback'] if v['ms']<cutoff],'prefix receipts')
    if not when:
        check(r==old['result'] and old['events'][-1]['ms']==end and r['complete'],'normal drift')
    check(bool(r['complete'])==(when is None) and not r['collision'] and r['trip_ms'] is None
          and not r['contact_issue'] and r['wheels']==4 and r['min_person_gap_m']>0,'plant safety')
    with np.load(path.with_suffix('.npz')) as cur, np.load(baseline.with_suffix('.npz')) as ref:
        check(set(cur.files)==set(ref.files),'archive schema')
        for key in ref.files:
            a,b=cur[key],ref[key]
            if when and key not in ('warm_pose','warm_rates','axis'):
                keep=when//20 + int(key in ('estimate','raw'))
                a,b=a[:keep],b[:keep]
            check(np.array_equal(a,b),'prefix array '+key)
        p,u,v=cur['plant'],cur['command'],cur['requested']
        check(len(p)==end//20 and p.shape[1]==45 and np.isfinite(p).all(),'trajectory')
        pose=np.vstack([cur['warm_pose'][-1],p[:,:7]])
    previous=np.vstack((np.zeros(3),u[:-1]))
    np.testing.assert_array_equal(u,previous+np.clip(v-previous,[-.02,-.02,-.04],[.02,.02,.04]))
    for event in events:
        j=event['ms']//20
        if not event['permit'] or event['truth']:
            check(not event['permit'] and not v[j:j+10].any(),'unauthorized movement')
        if j>=25:
            window=p[j-25:j]
            stopped=bool(np.hypot(window[:,7],window[:,8]).max()<=.01 and np.abs(window[:,12]).max()<=.05)
            check(stopped==event['stop'],'stability')
    points=np.array([scene['start']]+[t[1] for t in doc['tasks']])
    ids=np.repeat([x['index'] for x in events],10)[:len(p)]
    xy=pose[:-1,:2]
    a,b=points[ids],points[ids+1]
    ab=b-a
    frac=np.clip(np.sum((xy-a)*ab,axis=1)/np.maximum(np.sum(ab**2,axis=1),1e-12),0.,1.)
    dev=np.linalg.norm(xy-a-frac[:,None]*ab,axis=1)
    gap=np.minimum(xy,scene['size']-xy).min(axis=1)
    for left,bottom,right,top,_ in scene['boxes']:
        dx=np.maximum(np.maximum([left,bottom]-xy,xy-[right,top]),0.)
        gap=np.minimum(gap,np.linalg.norm(dx,axis=1))
    check(dev.max()<=.12 and gap.min()>=.67,'pose protection')
    false=accepted=late=0
    for reply in doc['feedback']:
        if reply['ms']>=cutoff:
            late+=1
            check(not reply['accepted'],'accepted expired')
        if not reply['accepted']:
            continue
        accepted+=1
        i=reply['ms']//20
        _,goal,h,_=doc['tasks'][reply['index']]
        w,x,y,z=pose[i,3:7]
        yaw=math.atan2(2*(z*w+x*y),w*w+x*x-y*y-z*z)
        false+=int(math.dist(goal,pose[i,:2])>.08 or abs(math.degrees(math.remainder(yaw-h,2*math.pi)))>5
                   or np.linalg.norm(p[i-25:i,7:9],axis=1).max()>.01 or np.abs(p[i-25:i,12]).max()>.05)
    check(accepted==meta['accepted'] and false==meta['false']==0,'truth receipt')
    result=dict(policy=policy,mode=mode,layout=sid,trip=when,ticks=len(p),completed=int(r['complete']),
                accepted=accepted,invalid=late,false=false,peak_dev_mm=float(1000*dev.max()),
                min_clearance_m=float(gap.min()),decision_sha256=meta['decision'],trace_sha256=meta['trajectory'])
    if when:
        result.update(braking(p,u,v,when))
        check(events[-1]['stop'] and meta['stop_after_ms']==
              min(e['ms']-when for e in events if e['ms']>=when and e['stop']),'stop')
        check(abs(result['max_offset_mm']-1000*meta['displacement_m'])<1e-8,'travel')
        result['dispatch_stable_ms']=meta['stop_after_ms']
    return result


def run(root,out):
    plan=load(root/'plan.json')
    gap=Path(plan['previous'])
    prior=Path(load(gap/'plan.json')['previous'])
    start=Path(load(prior/'plan.json')['prior'])
    maps={s['id']:s for s in load(Path(load(start/'起点校准/plan.json')['source'])/'layouts.json')}
    origin={(item.get('schedule','normal'),item['mode'],item['id']):item
            for d in (gap,prior) for item in load(d/'runs.json')}
    tests=load(root/'runs.json')
    expected={(k,m,s) for k in DEFAULTS for m in ('sparse_plus','sparse_minus') for s in maps}
    check(len(tests)==60 and {(i['policy'],i['mode'],i['id']) for i in tests}==expected,'60-case matrix')
    rows=[]
    for meta in tests:
        policy,mode,sid=meta['policy'],meta['mode'],meta['id']
        schedule=DEFAULTS[policy][0]
        parent=prior if schedule=='normal' else gap/schedule
        row=confirm(root/policy/mode/sid,parent/mode/sid,meta,origin[schedule,mode,sid],maps[sid])
        rows.append(row)
    summary={}
    for policy in DEFAULTS:
        group=[r for r in rows if r['policy']==policy]
        totals={k:sum(r[k] for r in group) for k in ['ticks','completed','accepted','false','invalid']}
        totals.update(peak_dev_mm=max(r['peak_dev_mm'] for r in group), min_clearance_m=min(r['min_clearance_m'] for r in group))
        if policy.startswith('long'):
            for k in ('stable_ms','dispatch_stable_ms','zero_ms','max_offset_mm','final_offset_mm','arc_mm',
                      'peak_decel_mps2','peak_yaw_decel_rps2','v0_mps','w0_rps','peak_speed_mps','observation_ms'):
                values=[r[k] for r in group]
                totals[k]=[min(values),max(values)]
        summary[policy]=totals
        print(policy,totals)
    with (out/'independent.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (out/'independent.json').open('x') as f:
        json.dump(summary,f,indent=2)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
