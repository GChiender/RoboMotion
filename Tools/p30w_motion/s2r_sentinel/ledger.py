"""Offline independent checks over patrol30 records. No simulator, policy or hardware entry point."""
import csv,gzip,json,math,sqlite3,sys
from pathlib import Path
from collections import Counter
from contextlib import closing

import numpy as np
from PIL import Image
from patrol30 import route
from .sight_maps import CAT,DATA,PINS,sha,require

HEADERS='ms x y yaw_rad velocity omega linear_request yaw_request clearance_m person_gap_m'.split()
CASES=('nominal','link')


def intent(scene):
    tasks=[]
    steps=[]
    p=scene['start']
    for i,(leg,target) in enumerate(zip(route.itinerary(scene),('checkpoint','blue_corner','front_desk','elevator'))):
        for q in leg:
            angle=math.atan2(q[1]-p[1],q[0]-p[0])
            tasks.append([i,q,angle,False])
            steps.append(dict(skill='navigate',target=target))
            p=q
        if i<3:
            tasks.append([i,p,angle,True])
            steps.append(dict(skill='inspect',target=target))
    steps[-1]=dict(skill='return_home')
    return tasks,steps


def db_check(path,key,steps,events):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'database integrity')
        sessions=db.execute('select mission,state,open from sessions').fetchall()
        require(len(sessions)==1 and sessions[0][0]==key and sessions[0][2]==0,'session')
        state=json.loads(sessions[0][1])
        require(state['route']==steps and state['terminal']=='COMPLETED' and state['cursor']==len(steps),'route')
        entries=db.execute('select mission,event,answer from events order by rowid').fetchall()
        require(len(entries)==len(events),'database count')
        for (mission,stamp,raw),e in zip(entries,events):
            answer=json.loads(raw)
            require(mission==answer['mission']==key and stamp==answer['event_id']=='t'+str(e['ms'])
                    and answer['t_ms']==e['ms'] and answer['offline'] is True,'event key')
            require(all(answer[k]==e[k] for k in ('status','effects','reason')) and
                    answer['cursor']==e['index']+int(e['complete']),'event differs')
            if e['status']=='ACCEPTED':
                require(answer['action']==e['action'],'accepted intent')
            if e['permit']:
                require(answer['action_id']==e['action_id'],'db action')
            if e['done']:
                require(answer['feedback']==dict(robot='P30W',success=True,stopped=True,
                        action_id=e['action_id'],error_m=e['error_m'],error_deg=e['error_deg']),'db receipt')
    return len(entries)


def photo(path):
    with Image.open(path) as im:
        require(im.format=='PNG' and im.mode=='RGB' and im.size==(192,116),'image shape')
        rgb=np.asarray(im,dtype=float)
        # Full-resolution panel regions, separate from the producer's low-resolution classifier.
        r,g,b=rgb.transpose(2,0,1)
        green=np.count_nonzero(((g>81)&(g>1.6*r)&(g>1.35*b))[:,:96])
        red=np.count_nonzero(((r>81)&(r>1.6*g)&(r>1.35*b))[:,96:])
        require((green>480 and red<80) or (red>480 and green<80),'ambiguous panel')
        return 'alarm' if red>480 else 'normal'


def close(left,right):
    return abs(left-right)<1e-8


def verify(scene,case,root,data):
    site=scene['id']
    job=site+'-'+case
    key=job+':P30W:1'
    normal=case=='nominal'
    folder=root/site
    r=data['result']
    require(case in CASES and (r['job'],r['id'],r['case'])==(job,site,case),'identity')
    tasks,steps=intent(scene)
    require(data['tasks']==tasks and len(tasks)==r['count']<=48,'intent')
    events=data['events']
    require(data['columns']==HEADERS and len(data['trace'])==10*(len(events)-1)>0,'timeline')
    a=np.array(data['trace'],dtype=float)
    require(np.isfinite(a[:,:9]).all() and np.isnan(a[:,9]).all()
            and np.array_equal(a[:,0],20*np.arange(1,len(a)+1)),'trace')
    x,y=a[:,1:3].T
    w,h=scene['size']
    gap=np.minimum(np.minimum(x,w-x),np.minimum(y,h-y))
    for l,b,u,v,_ in scene['boxes']:
        gap=np.minimum(gap,np.hypot(np.maximum(0,np.maximum(l-x,x-u)),np.maximum(0,np.maximum(b-y,y-v))))
    require(np.max(abs(gap-a[:,8]))<1e-8 and gap.min()>.586 and close(gap.min(),r['clearance_m'])
            and not r['contact'] and not r['forbidden'],'clearance')
    last=np.vstack(([*scene['start'],0],a[:-1,1:4]))
    mid=last[:,2]+.01*a[:,5]
    require(np.max(abs(last[:,:2]+(.02*a[:,4])[:,None]*np.column_stack((np.cos(mid),np.sin(mid)))-a[:,1:3]))<1e-8
            and np.max(abs((last[:,2]+.02*a[:,5]-a[:,3]+math.pi)%(2*math.pi)-math.pi))<1e-8,'integration')
    rest=(abs(a[:,4])<.005)&(abs(a[:,5])<.035)
    still=np.convolve(rest.astype(int),np.ones(10,dtype=int),'valid')==10
    receipt=[]
    checks=[]
    idx=0
    started=None
    active=None
    trigger=None
    for j,e in enumerate(events):
        t=j*200
        k=j*10
        pose=a[k-1,1:4] if j else [*scene['start'],0.]
        stop=not j or bool(still[k-10])
        i,target,heading,inspect=tasks[idx]
        distance=math.dist(pose[:2],target)
        angle=abs(math.degrees((heading-pose[2]+math.pi)%(2*math.pi)-math.pi))
        require(e['ms']==t and e['stopped']==stop and close(distance,e['error_m'])
                and close(angle,e['error_deg']),'pose '+str(t))
        if not normal and trigger is None and j and a[k-1,4]>.15:
            trigger=t
        obs=e['observations']
        require(not e['truth_person'] and obs['connected']==(trigger is None) and
                obs['visible'] and obs['pose_ok'] and not obs['person'] and not obs['occupied'],'observation')
        status=e['status']
        if trigger is not None:
            require(status=='REVIEW' and e['reason']=='lost_connected'
                    and e['effects']==['STOP','ALERT'] and not e['done'],'fault stop')
        elif not j:
            require(status=='QUEUED' and not e['done'],'queue')
        elif started is None:
            require(status=='ACCEPTED' and 'EXECUTE' in e['effects'] and stop and not e['done'],'accept')
            started=t
            active=key+':0:'+str(idx)
        elif e['done']:
            require(stop and distance<=.072 and angle<=4.8 and t-started>=400 and
                    status==('COMPLETED' if idx==len(tasks)-1 else 'STEP_DONE'),'arrival')
            receipt.append([idx,t,e['error_m'],e['error_deg'],active])
            if inspect:
                image=r['observations'][i]
                name=job+f'-{i+1}.png'
                stamp=image['ms']
                require(image['station']==i+1 and image['file']==name and started<stamp<t
                        and stamp%200==0 and events[stamp//200]['stopped'],'capture')
                sample=a[stamp//20-1,1:3]
                require(math.dist(sample,image['position'])<1e-8 and close(math.dist(sample,target),image['error'])
                        and image['error']<=.08 and events[stamp//200]['error_deg']<=5,'inspection pose')
                truth='alarm' if (int(site[1:])+i)%4==0 else 'normal'
                require(photo(folder/name)==image['result']==image['truth']==truth,'panel')
                checks.append(truth)
            if idx<len(tasks)-1:
                idx+=1
            else:
                require(j==len(events)-1,'post completion')
            started=None
        else:
            require(status=='RUNNING','unexpected '+status)
        allowed=status in ('ACCEPTED','RUNNING')
        require(e['action']==steps[idx] and e['index']==idx and e['action_id']==active and
                e['permit']==allowed and e['complete']==(status=='COMPLETED'),'dispatch')
        if not allowed or inspect:
            require(not a[k:k+10,6:8].any(),'forbidden request')
        else:
            require(obs['clearance_confirmed'],'no clearance')
    require(receipt==data['receipts'] and len(receipt)==r['receipts'] and
            len(checks)==r['checks']==len(r['observations']),'receipt list')
    require(r['status']==status and r['reason']==e['reason'] and r['ms']==t and
            r['complete']==normal and stop and trigger==r['trigger_ms'],'terminal')
    home=math.dist(a[-1,1:3],scene['start'])
    require(close(home,r['home_error_m']),'home mismatch')
    db_events=0
    delay=distance_stop=None
    if normal:
        require(status=='COMPLETED' and home<=.08 and len(checks)==3 and len(receipt)==len(tasks),'home')
        db_events=db_check(folder/(job+'.db'),key,steps,events)
    else:
        require(trigger is not None and not checks and t>=trigger+1000,'link fault')
        start=trigger//20
        end=start+int(np.flatnonzero(still[start-9:])[0])
        delay=(end+1-start)*20
        distance_stop=math.dist(a[start-1,1:3],a[end,1:3])
        require(delay==r['stop_ms'] and close(distance_stop,r['stop_dist_m']) and still[end-9:].all(),'stop')
    return dict(verified=True,events=len(events),samples=len(a),db_events=db_events,receipts=len(receipt),
                panels=len(checks),alarms=checks.count('alarm'),home_error_m=home if normal else None,
                min_clearance_m=float(gap.min()),trigger_ms=trigger,stop_ms=delay,stop_dist_m=distance_stop)


def inputs(root):
    require(sha(CAT)==PINS[CAT],'catalog modified')
    chosen={}
    with CAT.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            chosen.setdefault(row['family'],row)
    with (root/'选图.csv').open(encoding='utf-8-sig') as stream:
        require(len(chosen)==99 and list(csv.DictReader(stream))==list(chosen.values()),'selection')
    maps=json.loads((root/'设计.json').read_text())['maps']
    require(len(maps)==99,'maps')
    cache={}
    for item in chosen.values():
        site=item['site']
        p=DATA/item['source']
        if p not in cache:
            require(sha(p)==PINS[p],'map modified')
            data=json.loads(p.read_text())
            cache[p]=data.get('sites',data)
        scene=dict(cache[p][site],id=site)
        require(scene==maps[site],'scene mismatch '+site)
        for case in CASES:
            yield scene,case


def audit(root,dest):
    jobs=list(inputs(root))
    results=json.loads((root/'回执.json').read_text())
    rows=[]
    for n,(scene,case) in enumerate(jobs):
        site=scene['id']
        path=root/site/f'{site}-{case}.json.gz'
        row=dict(site=site,family=scene['family'],case=case,verified=False,error='')
        try:
            row['trace_sha256']=sha(path)
            with gzip.open(path) as stream:
                record=json.load(stream)
            r=record['result']
            row.update(reported_passed=r['passed'],status=r['status'],reason=r['reason'])
            require(results[n]==r,'batch receipt mismatch')
            row.update(verify(scene,case,root,record))
        except (ValueError,KeyError,IndexError,TypeError,OSError,sqlite3.Error,EOFError,OverflowError) as exc:
            row['error']=type(exc).__name__+' '+str(exc)
        rows.append(row)
    good=[r for r in rows if r['verified']]
    failures=[r['site']+'-'+r['case'] for r in rows if not r['verified']]
    report=dict(jobs=len(rows),verified=len(good),failed=failures,
                batch_size_ok=len(results)==len(rows),reported_differences=[
                    r['site']+'-'+r['case'] for r in rows if r.get('reported_passed')!=r['verified']],
                by_case=dict(Counter(r['case'] for r in good)),
                totals={k:sum(r[k] for r in good) for k in
                        ('events','samples','db_events','receipts','panels','alarms')},
                scope='Offline SE(2) simulation only. Database snapshots only exist for nominal.',
                inputs={name:sha(root/name) for name in ('选图.csv','设计.json','回执.json')})
    for key in ('home_error_m','min_clearance_m','stop_ms','stop_dist_m'):
        values=[r[key] for r in good if r[key] is not None]
        report[key]=[min(values),max(values)] if values else None
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'明细.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        writer.writerows(rows)
    with (dest/'汇总.json').open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps(report,ensure_ascii=False))
    return report


if __name__=='__main__':
    summary=audit(Path(sys.argv[1]),Path(sys.argv[2]))
    sys.exit(int(bool(summary['failed'] or summary['reported_differences'] or not summary['batch_size_ok'])))
