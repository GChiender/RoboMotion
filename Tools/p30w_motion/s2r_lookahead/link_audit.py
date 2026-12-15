"""Independent route, fault, SQLite and motion checks for phase-dependent loss."""
from contextlib import closing
from unittest.mock import patch
import json
import math
import sqlite3

import numpy as np

from .link import q,mission

need=q.need
engine=q.dispatch.engine
STATIONS={'outbound':1,'pivot':2,'home':3}


def phase(data):
    r=data['result']
    tasks=data['tasks']
    n=STATIONS[r['case']]
    signed=0
    for j,e in enumerate(data['events']):
        idx=e['index']
        leg,_,_,inspect=tasks[idx]
        if j and leg==n and signed==n and not inspect:
            v,w=data['trace'][10*j-1][4:6]
            trigger=(v>.15 if n==1 else abs(w)>.5 and abs(v)<.005 if n==2 else idx==len(tasks)-1 and v>.15)
            if trigger:
                need(r['trigger_ms']==j*200==e['ms'] and not e['stopped'],'wrong phase')
                return j,idx
        if e['done'] and data['tasks'][idx-1][3]:
            signed+=1
    raise ValueError('phase not reached')


def prefix(data,ref):
    r=data['result']
    job=r['job']
    original=ref['result']['job']
    j=r['trigger_ms']//200
    need(data['trace'][:10*j]==ref['trace'][:10*j],'trace prefix')
    for a,b in zip(data['events'][:j],ref['events'][:j],strict=True):
        expected=b['action_id'].replace(original,job) if b['action_id'] else None
        need(a==dict(b,action_id=expected),'event prefix')
    signed=[[*entry[:4],entry[4].replace(original,job)] for entry in ref['receipts'] if entry[1]<j*200]
    need(signed==data['receipts'] and len(signed)==r['receipts'],'receipt prefix')
    images=[dict(p,file=p['file'].replace(original,job)) for p in ref['result']['observations'] if p['ms']<j*200]
    need(r['observations']==images and len(images)==STATIONS[r['case']]==r['checks'],'panel prefix')


def stable(a,cut):
    small=(np.abs(a[cut:,4])<.005)&(np.abs(a[cut:,5])<.035)
    idx=np.flatnonzero(np.convolve(small.astype(int),np.ones(10,dtype=int),'valid')==10)
    need(len(idx),'no stop')
    end=int(idx[0])+9
    need(small[end:].all(),'drift after stop')
    return cut+end


def db_digest(e,key,steps):
    """Reconstruct the expected typed input instead of trusting the output's effect field."""
    t=e['ms']
    event=f't{t}'
    obs=dict(robot='P30W',event_id=event,kind='corridor',t_ms=t,fresh=True,depth_ok=True,
             healthy=True,estop=False,stopped=e['stopped'],**e['observations'])
    if obs['clearance_confirmed']:
        obs.update(clearance_observed_ms=t,clearance_source='corridor_range',clearance_clock='observation')
    proposal=dict(version='1.0',robot='P30W',request_id=key+':0:0:'+event,decision='EXECUTE',steps=steps)
    tick=dict(obs=obs,models=[dict(name='local_rules',reply=proposal)])
    if e['done']:
        tick['feedback']=dict(robot='P30W',action_id=e['action_id'],success=True,stopped=True,
                              error_m=e['error_m'],error_deg=e['error_deg'])
    typed=engine.Tick.model_validate(tick).model_dump()
    return engine.footprint(typed),typed['feedback'],proposal


def database(folder,data,steps):
    r=data['result']
    job=r['job']
    key=job+':P30W:1'
    normal=r['case']=='nominal'
    db_path=folder/(job+'.db')
    config=dict(version='1.0',mission_id=job,robot='P30W',revision=1,route=steps)
    with closing(sqlite3.connect(db_path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        need(db.execute('pragma integrity_check').fetchall()==[('ok',)],'SQLite')
        (entry,)=db.execute('select mission,digest,state,open from sessions').fetchall()
        name,signature,encoded,live=entry
        state=json.loads(encoded)
        need(name==state['key']==key and live==int(not normal) and state['route']==steps and
             engine.footprint(config)==signature,'session identity')
        rows=db.execute('select mission,event,digest,answer from events order by rowid')
        for (mission_key,event,token,body),e in zip(rows,data['events'],strict=True):
            actual=json.loads(body)
            digest,feedback,proposal=db_digest(e,key,steps)
            need(mission_key==key==actual['mission'] and actual['event_id']==event=='t'+str(e['ms']) and
                 actual['t_ms']==e['ms'] and actual['offline'] is True and digest==token,'input event')
            need(actual['cursor']==e['index']+int(e['complete']) and
                 all(actual[k]==e[k] for k in ('status','effects','reason')) and
                 actual.get('feedback')==feedback,'output event')
            if e['permit']:
                need(actual['action_id']==e['action_id'],'authorization identity')
            else:
                need('action_id' not in actual,'extra grant')
            if e['ms']==0:
                model=actual['model']
                need(model['command']==proposal and len(model['attempts'])==1 and
                     model['attempts'][0]['name']=='local_rules' and model['attempts'][0]['status']=='OK','provider')
            else:
                need('model' not in actual,'replan')
    return state


def locked(state,key,idx,steps,t):
    need(state['key']==key and state['terminal'] is None and state['cursor']==idx and
         state['queue']==steps[idx:] and state['route']==steps and state['active']==key+':0:'+str(idx)
         and state['guard']['last_ms']==t and state['fault']==state['guard']['fault']=='lost_connected',
         'lost checkpoint')


def coast(scene,a,cut,seed):
    """Drive the passive response from the last thirty inputs, then strictly zero demand."""
    need(np.isfinite(a[:,:9]).all() and np.isnan(a[:,9]).all() and
         np.array_equal(a[:,0],20*np.arange(1,len(a)+1)),'time base')
    tail=a[cut:]
    need(len(tail)==350 and not tail[:,6:8].any(),'post-loss command')
    plant=mission.Plant(scene['start'],seed)
    for v,z in a[cut-30:cut,6:8]:
        plant.step(v,z)
    plant.p=list(a[cut-1,1:3])
    plant.yaw,plant.v=a[cut-1,3:5]
    witness=[]
    for _ in range(len(tail)):
        plant.step(0.,0.)
        witness.append([*plant.p,plant.yaw,plant.v,plant.omega,mission.clearance(scene,plant.p)])
    need(np.max(abs(np.asarray(witness)-tail[:,[1,2,3,4,5,8]]))<1e-8 and
         np.min(tail[:,8])>.586,'passive motion')
    return stable(a,cut)


def check_loss(scene,data,ref,steps,state):
    r=data['result']
    j,idx=phase(data)
    prefix(data,ref)
    key=r['job']+':P30W:1'
    action_id=key+':0:'+str(idx)
    events=data['events']
    t=r['trigger_ms']
    need(len(events)==j+36 and len(data['trace'])==(j+35)*10 and
         r['ms']==t+7000 and not r['complete'] and r['status']=='REVIEW' and
         r['reason']=='lost_connected' and idx==len(data['receipts']),'terminal')
    a=np.asarray(data['trace'],dtype=float)
    cut=j*10
    end=coast(scene,a,cut,r['seed'])
    dt=(end+1-cut)*20
    need(dt<2000,'late stop')
    _,target,heading,_=data['tasks'][idx]
    for offset,e in enumerate(events[j:]):
        k=cut+10*offset
        pos=a[k-1,1:3].tolist()
        em=math.dist(pos,target)
        angle=abs(math.degrees((heading-a[k-1,3]+math.pi)%(2*math.pi)-math.pi))
        ahead=[x+(y-x)*min(.30,em)/max(em,1.e-6) for x,y in zip(pos,target)]
        obs=dict(person=False,visible=True,occupied=False,connected=offset>=10,
                 pose_ok=True,clearance_confirmed=mission.clear(scene,pos,ahead,.60))
        stopped=bool((abs(a[k-10:k,4])<.005).all() and (abs(a[k-10:k,5])<.035).all())
        need(e['observations']==obs and not e['truth_person'] and e['ms']==t+offset*200
             and e['stopped']==stopped and abs(e['error_m']-em)<1e-8 and
             abs(e['error_deg']-angle)<1e-8,'post-loss observation')
        need(e['status']=='REVIEW' and e['reason']=='lost_connected' and e['effects']==['STOP','ALERT']
             and e['index']==idx and e['action']==steps[idx] and not e['complete'] and not e['done']
             and not e['permit'] and (e['action_id']==action_id or offset>=20 and e['action_id'] is None),
             'post-loss authorization')
    locked(data['checkpoint'],key,idx,steps,t+3800)
    locked(state,key,idx,steps,t+7000)
    dup=data['duplicate']
    need(dup['status']=='DUPLICATE' and dup['reason']=='replay' and dup['effects']==[]
         and not dup['permit'] and not dup['complete'],'duplicate effect')
    start=a[cut-1,1:3]
    delta=np.cumsum(a[cut:,5])*.02*180/math.pi
    remaining=[a[end,1:3]]+[task[1] for task in data['tasks'][idx:]]
    path=sum(math.dist(x,y) for x,y in zip(remaining,remaining[1:]))
    true_left=.02*sum(abs(z[4]) for z in ref['trace'][cut:])
    return dict(trigger_ms=t,v_mps=float(a[cut-1,4]),omega_rad_s=float(a[cut-1,5]),
                cursor=idx,active=action_id,trigger_x_m=float(start[0]),trigger_y_m=float(start[1]),
                stop_ms=dt,stop_dist_m=math.dist(start,a[end,1:3]),
                coast_path_m=float(.02*abs(a[cut:end+1,4]).sum()),coast_deg=float(delta[end-cut]),
                peak_abs_deg=float(abs(delta).max()),final_deg=float(delta[-1]),
                stop_seen_ms=next(e['ms']-t for e in events[j:] if e['stopped']),
                remaining_actions=len(steps)-idx,remaining_inspections=3-r['checks'],
                remaining_plan_m=path,nominal_remaining_m=true_left,nominal_remaining_ms=ref['result']['ms']-t,
                restored_ms=t+2000,restarted_ms=t+4000,review_ticks=len(events)-j,
                granted_after=sum(e['permit'] for e in events[j:]),requests_after=int(a[cut:,6:8].any()),
                restored_locked=True,duplicate_cursor=dup['index'],duplicate_status=dup['status'],
                duplicate_cursor_ok=dup['index']==idx,restart_cursor=events[j+20]['index'],
                restart_action_id_ok=all(e['action_id']==action_id for e in events[j+20:]),
                durable_cursor=state['cursor'],durable_active=state['active'])


def check(root,scene,legs,case,data,ref,control_hash):
    site=scene['id']
    folder=root/site
    job=site+'-'+case
    r=data['result']
    with patch.object(q.ledger.route,'itinerary',lambda s: legs if s==scene else None):
        tasks,steps=q.ledger.intent(scene)
        need((r['job'],r['id'],r['case'],r['seed'])==(job,site,case,int(site[1:])*100) and
             data['tasks']==tasks and r['count']==len(tasks) and data['columns']==q.ledger.HEADERS,'identity')
        if case=='nominal':
            need(q.sha(folder/(job+'.json'))==control_hash and r['passed'],'previous control')
            verdict=q.ledger.verify(scene,'nominal',root,data)
            need(verdict['verified'],'reference audit')
    state=database(folder,data,steps)
    details={}
    if case!='nominal':
        need(ref is not None,'missing control')
        details=check_loss(scene,data,ref,steps,state)
    photos=[]
    for obs in r['observations']:
        path=folder/obs['file']
        original=folder/f"{site}-nominal-{obs['station']}.png"
        digest=q.sha(path)
        need(q.sha(original)==digest and q.ledger.photo(path)==obs['result']==obs['truth'],'image check')
        photos.append(dict(site=site,case=case,station=obs['station'],ms=obs['ms'],file=obs['file'],
                           truth=obs['truth'],result=obs['result'],error_m=obs['error'],sha256=digest))
    need(len(list(folder.glob(job+'-*.png')))==len(photos),'unexpected image')
    row=dict(status=r['status'],reason=r['reason'],complete=r['complete'],ms=r['ms'],
             events=len(data['events']),samples=len(data['trace']),receipts=r['receipts'],
             panels=len(photos),alarms=sum(p['truth']=='alarm' for p in photos),trigger_ms=r['trigger_ms'],
             stop_ms=details.get('stop_ms'),home_error_m=r.get('home_error_m'),
             min_clearance_m=min(x[8] for x in data['trace']),route_tasks=len(steps),
             adapter_consistent=details['duplicate_cursor_ok'] and details['restart_action_id_ok'] if details else None)
    return row,details,photos
