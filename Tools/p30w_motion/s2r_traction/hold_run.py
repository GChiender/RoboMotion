"""Closed-loop synthetic sensing -> local LangGraph -> ONNX -> MuJoCo. No transport."""
from concurrent.futures import ProcessPoolExecutor
import json,math,sys
from pathlib import Path
from math import atan2,cos,sin,dist,hypot,degrees
import numpy as np
from s2r_contact import grade_transfer as gt
from s2r_contact.grade import gc,ROOT,sha,require,write
from s2r_contact.grade_audit import read
from s2r_contact.grade_transfer_check import ARCHIVE
from s2r_contact.grade_dual import TRANSFER
from .hold import Monitor,Adapter
from .hold_plant import Plant

PLAN=ROOT/'unit_tests/task_p30w_s2r_traction/hold/plan.md'
KEY='5a4d4819d82d3dc1427557785f88905ad9e7901dcd71762ad0a1593961bbf631'
FAULTS=('missing','stale','late_clear','wrong_id','bad_arrival','occluded','repeat_person','drift')


def packet(w):
    # Synthetic map-frame odometry, no qvel input. Separate delayed inertial gyro channel.
    p=w.data.qpos
    return (round(float(p[0]),6),round(float(p[1]),6),round(gc.heading(p),5),round(float(w.aged[0][2]),5))


def scene_packet(t,mode):
    person=600<=t<2800 or (mode=='repeat_person' and 4020<=t<4220)
    hidden=1200<=t<1600 or (mode=='occluded' and t>=2800)
    return person and not hidden,not hidden,not (person or hidden)


def instant(x,y,yaw):
    return np.array([x,y,0.,cos(yaw/2),0.,0.,sin(yaw/2)])


def simulate(scene,terrain,model,kd,continuous,mark,mode,folder):
    sid=scene['id']
    path=folder/sid
    slope,band=gc.EXTRA[terrain]
    w,_=gc.ramp(scene,slope)
    lag=model=='fit1'
    if lag:gt.configure(w)
    require((w.limit[-4:]==60.).all(),'wheel clipping changed')
    probe=Plant(w,scene,slope,band)
    w.actor=gc.PatrolModes(w)
    probe.controller(w,kd,lag)
    m=Monitor(continuous)
    counts,tasks=gc.plan(scene)
    a=gc.Dispatch(sid+'-hold',':memory:',counts)
    hook=Adapter(a)
    if mode in ('wrong_id','bad_arrival'):hook.bad=mode
    states=[];commands=[];requests=[];mits=[];events=[];replies=[];checks=[];frames=[];warm=[]
    q=w.data.qpos;v=w.data.qvel
    cmd=np.zeros(3)
    def observe(t):
        x,y,yaw,gz=packet(w)
        if mode=='drift' and t>=5000:x+=.065*min(1.,(t-5000)/3000)
        stamp=t-60 if (mode=='stale' and t==1820) or (mode=='late_clear' and t==4780) else t
        if mode=='missing' and t==420:m.watch(t)
        else:m.observe(t,(x,y),gz,stamp,t-5)
        person,visible,clear=scene_packet(t,mode)
        m.cross(t,person or not visible,clear)
        frames.append((t,x,y,yaw,gz,stamp,t-5,person,visible,clear,m.peak,m.spin,m.stop,m.blocked,
               m.since if m.since is not None else -1,m.releasable(t),bool(m.fault)))
        return instant(x,y,yaw)
    for t in range(-3180,1,20):
        _,hit=probe.step(w,cmd)
        require(not hit,'initial contact')
        warm.append(np.r_[q[:7],v[:6]])
        est=observe(t)
    idx=0;phase=0;last=inp=trip=finished=None
    reason='timeline_limit';resume=None;first=None
    for t in range(0,900000,200):
        i,goal,h,inspect=tasks[idx]
        pos=dist(est[:2],goal)
        ang=abs(degrees(gc.wrap(h-gc.heading(est))))
        person,visible,clear=scene_packet(t,mode)
        enter=atan2(goal[1]-est[1],goal[0]-est[0])
        ahead=est[:2]+.24*np.array([cos(enter),sin(enter)])
        free=gc.clear(scene,list(est[:2]),list(ahead),.60)
        confirmed=bool(clear and m.clearance and free)
        if continuous and m.blocked and m.since is not None and 0<t-m.since<200:
            confirmed=False
        hook.before(t,m)
        if m.blocked and m.stop and first is None:first=t
        if inspect and last and inp is None and m.stop and gc.arrived(pos,ang,m.peak,m.spin):
            truth='alarm' if (int(sid[1:])+i)%4==0 else 'normal'
            inp=gc.classify(gc.panel(truth,1000+int(sid[1:])*7+i))
            checks.append(dict(ms=t,expected=truth,predicted=inp,station=i+1,action_id=last))
        done=bool(last and (not inspect or inp in ('normal','alarm')) and phase>=1500 and m.stop and
                  not m.blocked and not hook.review and not m.fault)
        signal=dict(visible=visible and inp!='unknown',person=person,clearance_confirmed=confirmed,
                    healthy=not m.fault and trip is None)
        attempted=hook.bad if done else None
        r=a.tick(t,m.stop,done=done,error_m=pos,error_deg=ang,**signal)
        hook.after(t,r)
        if done:
            replies.append(dict(index=idx,ms=t,pos=pos,ang=ang,velocity=m.peak,omega=m.spin,id=last,
                       injected=attempted,accepted=r['status'] in ('STEP_DONE','COMPLETED')))
            last=None
        if m.blocked and r['permit']:
            require(m.resumed(t),'unqualified release')
            resume=t
        if r['permit'] and r['status']=='ACCEPTED':
            require(m.stop,'begin when still moving')
        events.append(dict(ms=t,requested=idx,signal=signal,stop=m.stop,done=done,em=pos,ed=ang,
               local_fault=m.fault,operator=hook.operator,**r))
        if r['complete']:
            reason='complete';break
        if r['status']=='REVIEW':
            if finished is None:finished=t;reason=m.fault or r['reason']
            if t-finished>=600:break
        if r['index']!=idx:idx=r['index'];phase=0;inp=None
        if r['status']=='ACCEPTED':last=r['action_id'];phase=0
        enabled=r['permit'] and not inspect
        for j in range(10):
            prev=tasks[idx-1][1] if idx else scene['start']
            if trip is None and (gc.deviated(prev,tasks[idx][1],est) or gc.clearance(scene,est[:2])<.67):
                trip=t+20*j
                m.trip('route')
            permit=bool(enabled and phase==0 and not m.fault and not m.blocked and not hook.review)
            desired=gc.approach(est,goal,h,permit)
            if permit and any(desired):
                desired=gc.variant.adjust('center',est,goal,h,prev,desired)
            if r['permit'] and not any(desired):phase+=20
            if not r['permit']:phase=0
            cmd+=np.clip(np.asarray(desired)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            mit,hit=probe.step(w,cmd)
            est=observe(t+20*(j+1))
            states.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            commands.append(cmd.copy());requests.append(desired);mits.append(mit)
            # Evaluator terminates unsafe simulations. It never generates an arrival or permission.
            if hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1.-cos(math.pi/4):
                reason='collision' if hit else 'unstable';break
        if reason in ('collision','unstable'):break
    a.close()
    doc=dict(layout=sid,terrain=terrain,model=model,kd=kd,continuous=continuous,mode=mode,
       tasks=tasks,events=events,feedback=replies,checks=checks,reason=reason,
       blocked_stop_ms=first,resume_ms=resume,trip_ms=trip,contact_fault=getattr(probe,'issue',None),
       resets=m.resets,reference=mark,mark_ms=600,step_ms=20)
    write(path.with_suffix('.json'),doc)
    with path.with_suffix('.npz').open('xb') as file:
        np.savez_compressed(file,warm=warm,plant=states,command=commands,requested=requests,
            mit=mits,axis=w.actor.driver.walk.names,packet=frames,native=probe.controls[160:],
            hold=probe.phase[160:],effort=probe.effort,load=probe.load,mu=probe.mu,
            zone_x=probe.x,centers=probe.positions,elapsed=probe.elapsed,legs=gc.NAMES)
    print(folder.name,sid,reason,first,resume,len(replies),len(m.resets),flush=True)
    return dict(trace=path.with_suffix('.npz').relative_to(folder.parent).as_posix(),
          arrays=sha(path.with_suffix('.npz')),record=sha(path.with_suffix('.json')))


def worker(args):return simulate(*args)


def run(src,base):
    control=src/'制动辨识01'
    for title,digest in [('制动辨识01',ARCHIVE),('制动外推01',TRANSFER),('双模型制动01',KEY)]:
        require(sha(src/title/'SHA256SUMS')==digest,'old archive')
    frozen=src.parent/'原厂策略闭环/轮轴响应01/轮轴辨识/frozen.json'
    require(sha(frozen)==gt.SOURCE,'fit1 changed')
    marks=read(control/'plan.json')['fixed']
    layouts=gc.unseen()[2:]
    base.mkdir(exist_ok=True)
    require(not any(p.is_file() for p in base.rglob("*")),"only empty output")
    for name in ('primary','stress','fault'):(base/name).mkdir(exist_ok=True)
    groups={}
    def add(group,s,terrain,model,kd,continuous,mode='clean'):
        sid=s['id']
        folder=base/group/(model+'_k'+str(kd)+'_'+terrain+'_'+('hold' if continuous else 'once')+'_'+mode)
        folder.mkdir(exist_ok=True)
        mark=marks[terrain+'_'+sid]
        require(mark['at_ms']==600,'onset changed')
        groups.setdefault(group,[]).append((s,terrain,model,kd,continuous,mark,mode,folder))
    for model in ('sr9','fit1'):
        for terrain in gc.TERRAINS:
            for s in layouts:
                for c in (False,True):
                    add('primary',s,terrain,model,12,c)
                    if s['id'] in ('P39','P41') and terrain in ('up2','down_band'):
                        for kd in (5,6):add('stress',s,terrain,model,kd,c)
        for mode in FAULTS:add('fault',layouts[0],'up2',model,12,True,mode)
    inputs=[PLAN,*[Path(__file__).with_name(f+'.py') for f in ('hold','hold_plant','hold_run')]]
    write(base/'plan.json',dict(programs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        sr9=ARCHIVE,fit1_model=gt.SOURCE,fit1=TRANSFER,dual=KEY,marks=marks,
        groups={k:len(v) for k,v in groups.items()},faults=FAULTS))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name in ('primary','stress','fault'):
            data=list(pool.map(worker,groups[name]))
            write(base/name/'runs.json',data)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
