"""Agent-in-the-loop, virtual P30W only. Engine, simulated controller, 16 axes and feedback."""
import os
for flag in ['LANGCHAIN_TRACING_V2','LANGSMITH_TRACING']:os.environ[flag]='false'
from pathlib import Path
import sys,math,gzip,json
from math import atan2,cos,sin,hypot,degrees,dist
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .mission import plan,panel,classify,wrap,Dispatch
from .body import install,step,PatrolModes,heading
from .route import clear,clearance
from .scenes import scenes
from .batch import dump,sha

def clamp(x,m):return min(m,max(-m,x))
def control(q,goal,h,permit):
    if not permit:return [0.,0.,0.]
    dx,dy=goal[0]-q[0],goal[1]-q[1]
    yaw=heading(q)
    ahead=dx*cos(h)+dy*sin(h)
    side=-dx*sin(h)+dy*cos(h)
    angle=wrap(h-yaw)
    if ahead<=.024 and abs(angle)<.052:return [0.,0.,0.]
    if abs(angle)>.28:return [0.,0.,clamp(2.4*angle,.65)]
    speed=.20 if ahead>.28 else (.15 if ahead>.024 else 0.)
    lateral=clamp(2.6*side,.115)
    vel=min(speed,math.sqrt(.2**2-lateral**2))
    offset=clamp(1.55*side,.14)*min(1.,max(0.,(ahead-.08)/.32))
    return [vel,lateral,clamp(3.3*wrap(angle+offset),.65)]

def settle_control(q,goal,h,permit):
    cmd=control(q,goal,h,permit)
    ahead=(goal[0]-q[0])*cos(h)+(goal[1]-q[1])*sin(h)
    cmd[1]*=max(0.,min(1.,(ahead-.06)/.12))
    return cmd

def align_control(q,goal,h,permit):
    """Rejected simulation ablation, retained for reproducing the wall contact."""
    if not permit:return [0.,0.,0.]
    along=(goal[0]-q[0])*cos(h)+(goal[1]-q[1])*sin(h)
    if along<=.024:
        angle=wrap(h-heading(q))
        return [0.,0.,clamp(4.4*angle,.22) if abs(angle)>math.radians(1) else 0.]
    return settle_control(q,goal,h,permit)

def approach(q,goal,h,permit):
    cmd=settle_control(q,goal,h,permit)
    if cmd[0]>0:
        along=(goal[0]-q[0])*cos(h)+(goal[1]-q[1])*sin(h)
        cmd[2]=clamp(cmd[2]*(1.+(2.2/3.3)*max(0.,min(1.,(.35-along)/.25))),.65)
    return cmd

def deviated(a,b,p):
    x,y=b[0]-a[0],b[1]-a[1]
    s=max(0.,min(1.,((p[0]-a[0])*x+(p[1]-a[1])*y)/max(x*x+y*y,1.e-12)))
    return bool(hypot(p[0]-a[0]-s*x,p[1]-a[1]-s*y)>.12)

def arrived(dist,angle,vel,rate):
    return all(0<=v<=limit for v,limit in zip((dist,angle,vel,rate),(.08,5.,.01,.05)))

def trial(args):
    scene,out,inject,settle=args
    navigate=approach if settle=='approach' else settle_control if settle else control
    trip=None
    sid=scene['id'];counts,tasks=plan(scene)
    a=Dispatch(sid+'-body',':memory:',counts)
    w,xml=install(scene);w.actor=PatrolModes(w)
    q=w.data.qpos;v=w.data.qvel
    zero=[0.,0.,0.]
    warm=[]
    for _ in range(80):
        _,hit=step(w,zero)
        if hit:raise ValueError('initial contact')
        warm.append((hypot(*v[:2]),abs(v[5])))
    state=[];commands=[];targets=[];joints=[];vel_history=warm.copy();events=[];replies=[];images=[]
    idx=0;cmd=np.zeros(3);last=None;phase=0;event=None;hit=None
    failures=[];complete=False;reason='timeline_limit';finished=None
    stop_time=None;resume=None;stop_distance=None;gap=1.e4;inp=None;alarm=False
    for t in range(0,900000,200):
        i,goal,h,inspect=tasks[idx]
        pos=dist(q[:2],goal);ang=abs(degrees(wrap(h-heading(q))))
        peak=max((a for a,b in vel_history[-25:]),default=0.)
        rate=max((b for a,b in vel_history[-25:]),default=0.)
        stopped=bool(peak<=.01 and rate<=.05)
        if inject and event is None and not inspect and hypot(*v[:2])>.135 and pos>.75:
            event=t;start=q[:2].copy();theta=heading(q)
        age=t-event if event is not None else -1
        occ=0<=age<2200
        hidden=600<=age<1000
        enter=math.atan2(goal[1]-q[1],goal[0]-q[0])
        ahead=(q[0]+.24*cos(enter),q[1]+.24*sin(enter))
        distance_ok=clear(scene,list(q[:2]),ahead,.60) and (age<0 or abs((age-1100)*.00085)>.84)
        if event is not None and stop_time is None and stopped:
            stop_time=age;stop_distance=dist(start,q[:2])
        if inspect and last is not None and inp is None and stopped and arrived(pos,ang,peak,rate):
            truth='alarm' if (int(sid[1:])+i)%4==0 else 'normal'
            frame=panel(truth,1000+int(sid[1:])*7+i)
            name=sid+f'-{i+1}.png'
            frame.save(out/name)
            inp=classify(frame)
            images.append(dict(file=name,ms=t,station=i+1,predicted=inp,expected=truth,action_id=last))
        done=bool(last and (not inspect or inp in ('normal','alarm')) and phase>=1500 and stopped)
        if done and not arrived(pos,ang,peak,rate):
            failures.append(dict(index=idx,em=pos,ed=ang))
        signal=dict(visible=not hidden and inp!='unknown',person=occ and not hidden,clearance_confirmed=distance_ok)
        if trip is not None:
            signal['healthy']=False
            done=False
        r=a.tick(t,bool(stopped),done=done,error_m=float(pos),error_deg=float(ang),**signal)
        if done:
            replies.append(dict(index=idx,ms=t,pos=pos,ang=ang,velocity=peak,omega=rate,id=last,
                                accepted=r['status'] in ('STEP_DONE','COMPLETED')))
            last=None
        events.append(dict(ms=t,requested=idx,signal=signal,truth=occ,stop=stopped,done=done,em=pos,ed=ang,**r))
        if r['complete']:
            complete=True;reason=r['reason'];break
        if r['status']=='REVIEW':
            reason=r['reason']
            if finished is None:finished=t
            if t-finished>=600 and stopped:break
        if r['index']!=idx:
            idx=r['index'];phase=0;inp=None
        if r['status']=='ACCEPTED':last=r['action_id'];phase=0
        if age>=2200 and resume is None and r['permit']:resume=age-2200
        enabled=r['permit'] and not inspect
        if occ and enabled:raise RuntimeError('unexpected permission during crossing')
        for j in range(10):
            prev=tasks[idx-1][1] if idx else scene['start']
            if settle=='approach' and trip is None and (deviated(prev,tasks[idx][1],q) or clearance(scene,q[:2])<.67):
                trip=t+20*j
            desired=navigate(q,goal,h,enabled and phase==0 and trip is None)
            if r['permit'] and not any(desired):phase+=20
            if not r['permit']:phase=0
            cmd+=np.clip(np.asarray(desired)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            mit,hit=step(w,cmd)
            speed=hypot(v[0],v[1])
            vel_history.append((speed,abs(v[5])))
            state.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            commands.append(cmd.copy());targets.append(desired);joints.append(mit)
            if occ:
                off=(age+20*(j+1)-1100)*.00085
                pp=(start[0]+1.16*cos(theta)-off*sin(theta),start[1]+1.16*sin(theta)+off*cos(theta))
                gap=min(gap,dist(pp,q[:2])-.826)
            if hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1-math.cos(math.pi/4):
                reason='collision' if hit else 'unstable';break
        if reason in ('collision','unstable'):break
    a.close()
    result=dict(id=sid,complete=complete,reason=reason,sim_s=len(state)*.02,actions=len(tasks),receipts=len(replies),trip_ms=trip,
        accepted=sum(m['accepted'] for m in replies),checks=len(images),images=images,home_error=dist(scene['start'],q[:2]),
        trigger_ms=event,stop_ms=stop_time,stop_m=stop_distance,resume_after_clear_ms=resume,
        min_person_gap_m=gap if event is not None else None,collision=hit,refused=failures,
        max_position=max([m['pos'] for m in replies],default=None),max_angle=max([m['ang'] for m in replies],default=None))
    result['passed']=bool(complete and len(images)==3 and all(m['expected']==m['predicted'] for m in images)
         and result['accepted']==len(tasks) and not hit and not failures and gap>0 and
         (not inject or (stop_time is not None and stop_time<=2200 and resume is not None and resume>=2000)))
    with gzip.open(out/(sid+'.json.gz'),'xt') as f:
        json.dump(dict(result=result,tasks=tasks,events=events,feedback=replies),f,allow_nan=False)
    np.savez_compressed(out/(sid+'.npz'),plant=np.asarray(state),command=commands,requested=targets,
                        mit=joints,axis=w.actor.driver.walk.names,warm_rates=warm)
    dump(out/(sid+'.json'),result)
    print(sid,result['passed'],reason,result['accepted'],len(tasks),result['refused'][:1],flush=True)
    return result

def run(out,layouts,inject=True,workers=15,settle='approach'):
    out.mkdir(parents=True)
    src=Path(__file__)
    dump(out/'controller.json',dict(sha256=sha(src),crossing=inject,settle=settle,period_ms=20,guard_ms=200,warmup_steps=80))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(trial,[(s,out,inject,settle) for s in layouts]))
    dump(out/'results.json',data)
    print('passed',sum(r['passed'] for r in data),len(data))
if __name__=='__main__':
    selected=scenes()
    ids=[s for s in sys.argv[2:] if s not in ('--settle','--baseline')]
    if ids:selected=[s for s in selected if s['id'] in ids]
    if not selected or (ids and len(ids)!=len(selected)):raise ValueError('invalid scene selection')
    run(Path(sys.argv[1]),selected,settle=False if '--baseline' in sys.argv else True if '--settle' in sys.argv else 'approach')
