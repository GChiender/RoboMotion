"""Independent read-only patrol archive verifier. No simulator, graph or control imports."""
from pathlib import Path
from collections import Counter
from contextlib import closing
import csv,sys,json,gzip,math,hashlib,sqlite3
import numpy as np
from PIL import Image

CASES=('nominal','drift','cross','combined','blocked','link','camera','pose')
FAULT={'link':'lost_connected','pose':'lost_pose_ok','blocked':'action_timeout','camera':'action_timeout'}
SITES=['checkpoint','blue_corner','front_desk','elevator']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def close(a,b):return np.allclose(a,b,atol=1e-9,rtol=0.)
def check_arrays(z,m,raw):
    a=np.array(z['trace'],dtype=float)
    t,x,y,angle,v,w,u,r,gap,ped=a.T
    require(len(t)>0 and np.array_equal(t,np.arange(1,len(a)+1)*20),'20ms grid')
    require(np.isfinite(a[:,:9]).all(),'nonfinite')
    require(0<=min(u) and max(u)<=.20 and max(abs(r))<=1.,'speed limit')
    # Reconstruct motion from commands, ignoring stored position and speed channels.
    p=z['result']['parameters']
    lag=p['lag_ms']//20
    linear=np.pad(u,(lag,0))[:len(a)]
    decay=np.exp(-.02/p['linear_tau_s'])
    require(close(v,decay*np.r_[0.,v[:-1]]+(1-decay)*linear*p['linear_gain']),'translation dynamics')
    turn=np.pad(r,(lag,0))[:len(a)]
    yaw=np.zeros(len(a))
    for j,key in enumerate(['positive','negative']):
        sign=1 if not j else -1
        scaled=np.interp(np.maximum(turn*sign,0),raw['knots'],[0.,0.,raw['anchors'][j],.54,1.])
        yaw+=sign*np.convolve(scaled,raw[key])[:len(a)]
    yaw*=p['yaw_gain']
    require(close(w,yaw),'rotation dynamics')
    q=np.cumsum(yaw*.02)
    require(close(np.sin(angle),np.sin(q)) and close(np.cos(angle),np.cos(q)),'yaw integral')
    require(close(x,m['start'][0]+np.cumsum(np.cos(q-.01*yaw)*v*.02)) and
            close(y,m['start'][1]+np.cumsum(np.sin(q-.01*yaw)*v*.02)),'translation integral')
    wall=np.minimum.reduce([x,y,m['size'][0]-x,m['size'][1]-y])
    for left,bottom,right,top,_ in m['boxes']:
        dx=np.maximum(np.maximum(x-right,left-x),0.)
        dy=np.maximum(np.maximum(y-top,bottom-y),0.)
        wall=np.minimum(wall,np.hypot(dx,dy))
    require(close(wall,gap) and min(wall)>.586,'map clearance')
    crosses=z['result']['case'] in ('cross','combined')
    trig=z['result']['trigger_ms']
    if crosses:
        ref=a[trig//20-1]
        heading=ref[3]
        at=(t>trig)&(t<=trig+2200)
        offset=(t[at]-trig-1100)*.00085
        px=ref[1]+1.16*np.cos(heading)-offset*np.sin(heading)
        py=ref[2]+1.16*np.sin(heading)+offset*np.cos(heading)
        radius=np.hypot(px-x[at],py-y[at])-.24
        require(close(ped[at],radius) and np.isnan(ped[~at]).all() and min(radius)>.586,'physical person overlap')
    else: require(np.isnan(ped).all(),'unexpected crossing')
    return a

def panel(file):
    # Count saturated colour pixels at native resolution with no resizing.
    with Image.open(file) as img:
        require(img.size==(192,116),'dimensions')
        r,g,b=np.array(img.convert('RGB'),dtype=int).transpose(2,0,1)
    red=((r-g>70)&(r-b>70)).sum()
    green=((g-r>70)&(g-b>35)).sum()
    if red>300 and green<50:return 'alarm'
    if green>300 and red<50:return 'normal'
    return 'unknown'

def check_db(db,z):
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as handle:
        require(handle.execute('pragma integrity_check').fetchall()==[('ok',)],'sqlite integrity')
        sessions=handle.execute('SELECT mission,digest,state,open FROM sessions').fetchall()
        require(len(sessions)==1,'sqlite session')
        key,config_hash,record,flag=sessions[0]
        session=json.loads(record)
        expected=z['result']['job']+':P30W:1'
        require(key==expected and not flag and session['terminal']=='COMPLETED' and
                session['cursor']==len(z['tasks']) and session['active'] is None,'sqlite completion')
        config={k:session[k] for k in ['version','robot','mission_id','revision','route']}
        require(config_hash==hashlib.sha256(json.dumps(config,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'sqlite config')
        rows=handle.execute('SELECT mission,event,answer FROM events ORDER BY rowid').fetchall()
        require(len(rows)==len(z['events']),'sqlite count')
        for (mission,event,answer),obs in zip(rows,z['events']):
            val=json.loads(answer)
            require(mission==val['mission']==key and event==val['event_id']==f"t{obs['ms']}" and
                    val['t_ms']==obs['ms'] and val['offline'] and
                    all(obs[k]==val[k] for k in ('status','effects','reason')),'sqlite event')
            if val['status']=='QUEUED':
                require(val['model']['selected']=='local_rules' and val['model']['command']['steps']==session['route'],'sqlite decision')
            if 'action_id' in val:require(obs['action_id']==val['action_id'],'sqlite id')
            if 'action' in val:require(obs['action']==val['action'],'sqlite action')
            if obs['done']:
                require(val['feedback']==dict(robot='P30W',action_id=obs['action_id'],success=True,stopped=True,
                    error_m=obs['error_m'],error_deg=obs['error_deg']),'sqlite receipt')
        return len(rows)

def check_events(z,m,a,folder):
    summary=z['result'];job=summary['job'];case=summary['case']
    job_key=job+':P30W:1'
    e=z['events'];tasks=z['tasks'];trigger=summary['trigger_ms']
    require(len(a)==10*(len(e)-1) and summary['ms']==int(a[-1,0]),'time grid')
    require(tasks==m['tasks'] and len(tasks)==sum(m['counts'])+3,'map schedule')
    require(close([t[1] for t in tasks if t[3]],m['points']) and close(tasks[-1][1],m['start']),'wrong destination')
    normal=case not in FAULT
    if case in ('nominal','drift'):
        require(trigger is None,'event clock')
    else:
        require(trigger is not None,'missing trigger')
        if case!='camera':
            require(trigger==next(t for t in range(200,len(a)*20,200) if a[t//20-1,4]>.15),'trigger timing')
    ok=(abs(a[:,4])<.005)&(abs(a[:,5])<.035)
    at_rest=np.convolve(ok.astype(int),np.ones(10,dtype=int))[:len(a)]==10
    pos=np.vstack([[*m['start'],0],a[9::10,1:4]])
    quiet=np.r_[True,at_rest[9::10]]
    blocked=since=resumed=active=None
    sent=[];calls=set();receipts=set();hold=0;moving_after=0;done_i=0
    true_person=detected=occluded=clear_samples=0
    for i,event in enumerate(e):
        ms=i*200
        status=event['status'];o=event['observations']
        require(event['ms']==ms and quiet[i]==event['stopped'],'stopped flag')
        age=ms-trigger if trigger is not None else -1
        actual=case in ('cross','combined') and 0<=age<2200
        hidden=actual and 600<=age<1000
        require(event['truth_person']==actual and o['person']==(actual and not hidden) and
                o['visible']==(not hidden and not (case=='camera' and age>=0)) and
                o['occupied']==(case=='blocked' and age>=0) and
                o['connected']==(case!='link' or age<0) and o['pose_ok']==(case!='pose' or age<0),'disturbance')
        true_person+=actual;detected+=o['person'];occluded+=hidden
        if actual or not o['visible'] or o['occupied']:
            blocked=True;since=None
        elif blocked:
            if not o['clearance_confirmed']:
                since=None
            elif since is None:
                since=ms
            if since is not None:
                clear_samples+=1
                if ms-since>=2000:blocked=False
        armed=not blocked and o['connected'] and o['pose_ok'] and not actual
        permit=event['permit']
        require(not permit or armed,'premature release')
        require(permit==(status in ('ACCEPTED','RUNNING')),'permit mismatch')
        if not permit:
            hold+=1
            seg=a[10*i:10*i+10]
            require(not np.any(seg[:,6:8]),'motion without permit')
            moving_after+=np.count_nonzero((abs(seg[:,4])>=.005)|(abs(seg[:,5])>=.035))
        if 'RESUME' in event['effects']:
            require(resumed is None and armed and permit and event['stopped'] and since is not None and ms-since>=2000,'resume')
            resumed=ms-trigger-2200
        if status in ('HOLD','REVIEW'): require('STOP' in event['effects'],'no STOP')
        if status=='REVIEW': require('ALERT' in event['effects'],'no alert')
        station,target,head,inspect=tasks[done_i]
        xy=pos[i,:2];ang=pos[i,2]
        em=math.dist(xy,target);ed=abs(math.degrees(math.remainder(head-ang,math.tau)))
        require(abs(em-event['error_m'])<1e-8 and abs(ed-event['error_deg'])<1e-8,'independent goal error')
        expected_id=f'{job_key}:0:{done_i}'
        if status=='ACCEPTED':
            expected='inspect' if inspect else 'return_home' if done_i==len(tasks)-1 else 'navigate'
            require(not active and event['stopped'] and 'EXECUTE' in event['effects'] and
                    event['action']['skill']==expected and event['action_id']==expected_id and
                    (expected=='return_home' or event['action']['target']==SITES[station]) and
                    expected_id not in calls,'accepted order or duplicate')
            active=ms;calls.add(expected_id)
        if permit:require(active is not None and event['action_id']==expected_id,'unknown action')
        if active is not None and ms-active>=30000:
            require(status=='REVIEW' and event['reason']=='action_timeout','timeout')
        if event['done']:
            require(em<=.08 and ed<=5.0 and quiet[i] and status in ('STEP_DONE','COMPLETED') and
                    expected_id in calls and event['action_id']==expected_id and active is not None
                    and active<ms<active+30000 and expected_id not in receipts,'replayed or invalid arrival')
            if inspect:
                obs=summary['observations'][station]
                require(active<obs['ms']<=ms and obs['result']!='unknown','inspection skipped')
            sent.append([done_i,ms,event['error_m'],event['error_deg'],expected_id])
            done_i+=1;active=None;receipts.add(expected_id)
        require(event['index']==min(done_i,len(tasks)-1),'unexpected cursor')
    require(sent==z['receipts'] and len(sent)==summary['receipts'],'receipt archive')
    require(quiet[-1] and summary['complete']==normal and summary['status']==e[-1]['status'] and
            e[-1]['complete']==normal,'terminal status')
    if normal:
        require(done_i==len(tasks) and calls==receipts and len(summary['observations'])==3 and
                math.dist(pos[-1,:2],m['start'])<=.08 and e[-1]['status']=='COMPLETED','incomplete')
    else:
        require(e[-1]['status']=='REVIEW' and e[-1]['reason']==FAULT[case] and
                len(calls)==len(receipts)+1,'unexpected fault')
        first=next(t for t in e if t['status']=='REVIEW')
        require(first['ms']==(active+30000 if case in ('blocked','camera') else trigger),'fault timing')
        require(not any(t['permit'] for t in e[trigger//200:]),'rearmed after permanent failure')
    require(resumed==summary['resume_after_clear_ms'] and (resumed is not None)==(case in ('cross','combined')),'clearance summary')
    if trigger is not None:
        last=trigger//20-1
        first=int(np.flatnonzero(at_rest[last+1:])[0])+last+1
        require(first*20+20-trigger==summary['stop_ms'] and
                abs(math.dist(a[first,1:3],a[last,1:3])-summary['stop_dist_m'])<1e-9,'stopping distance')
    labels=Counter()
    for i,obs in enumerate(summary['observations']):
        expected='alarm' if (int(m['id'][1:])+i)%4==0 else 'normal'
        f=f'{job}-{i+1}.png'
        require(obs['file']==f and obs['station']==i+1 and expected==obs['truth'],'panel label')
        label=panel(folder/f)
        require(label==obs['result'] and label==('unknown' if case=='camera' else expected),'image result')
        require(math.dist(obs['position'],m['points'][i])<=.08 and quiet[obs['ms']//200],'image location')
        labels[label]+=1
    return dict(job=job,case=case,events=len(e),samples=len(a),no_permit_samples=10*(hold-1),
                residual_motion_samples=int(moving_after),receipts=len(sent),accepted=len(calls),
                person_truth=true_person,visible_detections=detected,occlusion=occluded,
                hold_clearance_readings=clear_samples,resume_ms=resumed,stop_ms=summary['stop_ms'],
                stop_dist_m=summary['stop_dist_m'],alarm=labels['alarm'],normal=labels['normal'],
                unknown=labels['unknown'],nominal_db_events=0),calls,receipts

def load(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def verify(o):
    version=read(o/'inputs.json')
    require(all(sha(Path(f))==h for f,h in version['sources'].items()),'source changed since simulation')
    model=read(next(Path(f) for f in version['sources'] if f.endswith('/model_v2.json')))
    rows=read(o/'results.json')
    by_name={r['job']:r for r in rows}
    jobs=[(f'P{i:02d}',c) for i in range(1,31) for c in CASES]
    require(len(rows)==len(by_name)==len(jobs) and len(list(o.glob('P*/*.json.gz')))==240,'job count')
    all_calls=set();all_receipts=set();report=[]
    for site,case in jobs:
        folder=o/site;m=read(folder/'map.json')
        job=site+'-'+case
        z=load(folder/(job+'.json.gz'))
        require(z['result']==by_name[job]==read(folder/(job+'.json')) and m['id']==site,'batch summary')
        try:
            a=check_arrays(z,m,model)
            row,ids,received=check_events(z,m,a,folder)
            require(not all_calls.intersection(ids) and not all_receipts.intersection(received),'cross-job replay')
            all_calls.update(ids);all_receipts.update(received)
            if case=='nominal':row['nominal_db_events']=check_db(folder/(job+'.db'),z)
        except Exception as exc:
            raise RuntimeError(job) from exc
        report.append(row)
    return report

if __name__=='__main__':
    o=Path(sys.argv[1]);out=Path(sys.argv[2])
    results=verify(o)
    grouped={}
    for case in [*CASES,'all']:
        part=[r for r in results if case=='all' or r['case']==case]
        sums={k:sum(r[k] for r in part) for k in part[0] if k not in ('job','case','resume_ms','stop_ms','stop_dist_m')}
        for k in ('stop_ms','resume_ms','stop_dist_m'):
            vals=[r[k] for r in part if r[k] is not None]
            if vals:sums[k]={'min':float(min(vals)),'max':float(max(vals)),'median':float(np.median(vals))}
        grouped[case]=dict(validated=len(part),**sums)
    summary=dict(source=str(o),script_sha256=sha(Path(__file__)),results_sha256=sha(o/'results.json'),
                 inputs_sha256=sha(o/'inputs.json'),cases=grouped,available_sqlite=len(list(o.glob('P*/*.db'))),
                 limits=['simulation only','synthetic occupancy and camera','no hardware','no learned object recognition'])
    print(json.dumps(grouped['all'],indent=2))
    with (out/'audit-results.json').open('x') as f:json.dump(summary,f,indent=2)
    with (out/'audit-rows.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader();w.writerows(results)
