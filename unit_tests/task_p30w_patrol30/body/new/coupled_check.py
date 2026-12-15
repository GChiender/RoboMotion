"""Independent read-only evidence check. No controller, Agent or policy import."""
import sys,hashlib,math,gzip,json,collections
from pathlib import Path
from PIL import Image
import numpy as np
from patrol30.extra import extra as scenes

root=Path(sys.argv[1])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def check(scene):
    sid=scene['id']; meta=read(root/(sid+'.json'))
    rec=json.load(gzip.open(root/(sid+'.json.gz')))
    assert rec['result']==meta
    events=rec['events']; tasks=rec['tasks']; replies=rec['feedback']
    with np.load(root/(sid+'.npz')) as f:
        a=f['plant']; u=f['requested'];c=f['command']
        assert len(set(f['axis']))==16 and f['mit'].shape==(len(a),16,6) and a.shape==(len(a),45)
        assert all(np.isfinite(f[key]).all() for key in ('plant','command','requested','mit'))
    xy=a[:,:2]
    w,x,y,z=a[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    vel=np.linalg.norm(a[:,7:9],axis=1);om=abs(a[:,12])
    assert (np.max(abs(c-np.vstack(([0.,0.,0.],c[:-1]))),axis=0) <= [.0200001,.0200001,.0400001]).all()
    entry=meta['trigger_ms'];start=entry//20
    assert vel[start-1]>.135
    hold=slice(start,start+210)
    assert not u[hold].any()
    i=np.flatnonzero(np.any(c[start:start+110]!=0,axis=1))
    ramp=0 if not len(i) else (i[-1]+1)*20
    anchor=xy[start-1];h=yaw[start-1]
    direction=np.array([math.cos(h),math.sin(h)])
    offset=xy[hold]-anchor
    path=np.arange(20,2201,20)[:,None]
    person=direction*1.16+(path-1100)*.00085*np.array([-direction[1],direction[0]])
    gap=np.min(np.linalg.norm(person-offset[:110],axis=1))-.826
    assert abs(gap-meta['min_person_gap_m'])<1e-8
    tasklog=[];last=None;images=[];stop_time=resume=None;prev=None
    for e,j in zip(events,range(len(events))):
        tick=e['ms']; i=tick//20; idx=e['requested'];station,goal,angle,inspect=tasks[idx]
        assert tick==j*200
        if idx==0:prev=scene['start']
        elif not inspect:prev=tasks[idx-1][1]
        if inspect:
            assert math.dist(goal,scene['points'][station])<1e-10 and tasks[idx-1][1:3]==[goal,angle]
        else:assert abs(math.remainder(angle-math.atan2(goal[1]-prev[1],goal[0]-prev[0]),2*math.pi))<1e-8
        if i==0:continue
        em=math.dist(xy[i-1],goal)
        ed=abs(math.degrees(math.remainder(angle-yaw[i-1],2*math.pi)))
        speed=vel[max(0,i-25):i].max();rate=om[max(0,i-25):i].max()
        still=bool(speed<=.01 and rate<=.05)
        assert abs(e['em']-em)<1e-7 and abs(e['ed']-ed)<1e-7
        assert still==e['stop']
        age=tick-entry
        if age>=0 and still and stop_time is None:stop_time=age
        if age>=2200 and e['permit'] and resume is None:resume=age-2200
        assert e['truth']==(0<=age<2200)
        if 0<=age<4200:
            assert not e['permit'] and e['status']=='HOLD' and 'STOP' in e['effects']
        if not e['permit'] or inspect:assert not u[i:i+10].any()
        if e['status']=='ACCEPTED':
            assert last is None and still and idx==len(tasklog)
            last=(e['action_id'],tick)
        if e['done']:
            r=replies[len(tasklog)]
            assert r['id']==last[0] and r['index']==idx and r['ms']==tick
            assert 1500<=tick-last[1]<30000 and still and not u[i-75:i].any()
            assert max(abs(r[k]-x) for k,x in zip(('pos','ang','velocity','omega'),(em,ed,speed,rate)))<1e-7
            ok=bool(em<=.08 and ed<=5 and still)
            assert r['accepted']==ok==(e['status'] in ['STEP_DONE','COMPLETED'])
            if not ok:assert e['status']=='REVIEW' and not e['permit']
            if inspect:
                image=meta['images'][len(images)]
                assert image['action_id']==last[0] and last[1]<=image['ms']<=tick and image['station']==station+1
                with Image.open(root/image['file']) as source:
                    rgb=np.asarray(source.convert('RGB'),float)
                red,green,blue=rgb.transpose(2,0,1)
                detected='alarm' if ((red>green*2)&(red>100)).sum()>400 else 'normal' if ((green>red*2)&(green>100)).sum()>400 else 'absent'
                assert detected==image['expected']==image['predicted']
                images.append(detected)
            tasklog.append(dict(idx=idx,station=station+1,inspect=inspect,begin_ms=last[1],done_ms=tick,position_m=em,angle_deg=ed,speed_mps=speed,omega_rps=rate,accepted=ok))
            last=None
    assert len(tasklog)==len(replies)
    assert stop_time==meta['stop_ms'] and resume==meta['resume_after_clear_ms']
    assert abs(meta['stop_m']-math.dist(xy[start+stop_time//20-1],anchor))<1e-8
    assert math.dist(tasks[-1][1],scene['start'])<1e-10 and len(images)==len(meta['images'])
    goal=math.dist(xy[-1],scene['start'])
    assert abs(goal-meta['home_error'])<1e-8
    success=bool(len(tasklog)==len(tasks) and len(images)==3 and all(r['accepted'] for r in tasklog) and
                 events[-1]['status']=='COMPLETED' and goal<=.08 and gap>0 and stop_time<=2200 and resume>=2000 and
                 tilt.max()<45 and min(a[:,2])>=.25 and not meta['collision'])
    assert success==meta['passed']
    return dict(id=sid,passed=success,reason=meta['reason'],tasks=tasklog,images=images,
                stop_ms=stop_time,resume_ms=resume,stop_net_m=meta['stop_m'],min_gap_m=gap,
                hold_peak_m=np.linalg.norm(offset,axis=1).max(),hold_peak_forward_m=(offset@direction).max(),
                residual_ms=int(ramp),speed_at_trigger_mps=vel[start-1],max_tilt_deg=tilt.max(),
                min_z_m=min(a[:,2]),home_error_m=goal,requested_nonzero_during_hold=0,source=sha(root/(sid+'.npz')))
if __name__=='__main__':
    rows=[]
    for scene in scenes():
        if len(sys.argv)>2 and scene['id'] not in sys.argv[2:]:continue
        print(scene['id'],flush=True);rows.append(check(scene))
    tasks=[x for row in rows for x in row['tasks']]
    report=dict(rows=rows,total=len(rows),passed=sum(r['passed'] for r in rows),
      receipts=len(tasks),accepted=sum(t['accepted'] for t in tasks),images=sum(len(r['images']) for r in rows),
      reason=dict(collections.Counter(r['reason'] for r in rows)),
      maxima={k:max(r[k] for r in rows) for k in ['hold_peak_m','hold_peak_forward_m','residual_ms','stop_ms','stop_net_m','max_tilt_deg']},
      minima={k:min(r[k] for r in rows) for k in ['min_gap_m','min_z_m','resume_ms']},
      receipt_max={k:max(t[k] for t in tasks) for k in ['position_m','angle_deg','speed_mps','omega_rps']})
    print({k:v for k,v in report.items() if k!='rows'})
    if len(rows)==6:
        with Path(__file__).with_name('coupled_audit.json').open('x') as f:json.dump(report,f,indent=2)
