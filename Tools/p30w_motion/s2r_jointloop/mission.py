"""Full virtual missions. Only the sensor layer and independent validator see truth."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import atan2,cos,sin,hypot,dist,degrees
import sys,json,random
import numpy as np
from s2r_traction.halls import layouts,scenes,extra,unseen
from s2r_traction.hold_run import gt,Plant,Adapter,gc,require,sha,write,instant,packet
from s2r_traction.hold_beacon import Check
from . import sight
from .bus import PairBus
from .fusion import Safety,Conservative
from .land import GeometryGate
from .land_camera import render

COLUMNS=['ms','step','x','y','heading','gyro','stop','blocked','clear_start','eligible','sensor_clear',
         'camera_block','early','front','rear','serial','age_ms','permitted','trip','connected']
FAULTS=('pair_loss','dark','repeat','overage','gpt','telemetry','pose','common','depth','receipt','pulse','second')
CLOCK=20


def corridor(scene,xy,goal):
    angle=atan2(goal[1]-xy[1],goal[0]-xy[0])
    r=max(.10,min(.24,dist(xy,goal)))
    return gc.clear(scene,xy,[xy[0]+r*cos(angle),xy[1]+r*sin(angle)],.60)


def setup(scene,terrain,model):
    slope,band=(0,False) if terrain=='flat' else gc.EXTRA[terrain]
    w,_=gc.ramp(scene,slope)
    lag=model=='fit1'
    if lag:gt.configure(w)
    probe=Plant(w,scene,slope,band)
    w.actor=gc.PatrolModes(w)
    probe.controller(w,12,lag)
    return w,probe


class Sensors:
    def __init__(self,scene,mode,seed):
        self.probe_scene=scene
        self.settle=Conservative(True)
        self.origin=None
        self.start=None
        self.mode=mode
        self.old=None
        self.check=Check()
        self.pending={}
        self.history={}
        self.bus=PairBus()
        self.probe=GeometryGate(scene)
        self.rng=random.Random(seed)
        self.cam=[]
        self.anchors=[]
        self.exposures=[]
        self.geometry=[]
        self.ranges=[]

    def update(self,t,w,m,goal,trigger):
        # Virtual rig. The true pose history is retained on the rendering side only.
        q=w.data.qpos
        x,y,h,gz=packet(w)
        pose=(float(q[0]),float(q[1]),gc.heading(q))
        if trigger and self.origin is None:
            self.origin=pose
            self.start=t
        age=t-self.start if self.start is not None else -9999
        if self.mode in ('pose','common'):x+=.065*min(1.,max(0.,(t-5000)/3000))
        if self.mode=='telemetry' and age==860:
            m.watch(t)
            self.settle=Conservative(True)
        else:
            m.observe(t,(x,y),gz,t,t-5)
            self.settle.observe(t,(x,y),gz,t,t-5)
        self.history[t]=(q[:7].copy(),(x,y,h))
        self.history.pop(t-300,None)
        if t%100==0:
            self.pending[t+100]=(t,round(x if self.mode=='common' else float(q[0]),2),round(float(q[1]),2))
        msg=self.pending.pop(t,None)
        fail=self.check.observe(t,(x,y),msg)
        if msg:self.anchors.append((t,*msg))
        if fail:m.trip(fail)
        if t>=-80:
            serial=(t+80)//20
            for c in (0,1):
                flag,lag,im=sight.packet(self.origin,self.start,t,pose,self.old,c,self.rng)
                stamp=t-4*c
                if self.mode=='dark' and age>=1240:
                    im=sight.image(pose,None,c,True)
                    flag=sight.interpret(im)
                copies=1
                if age==320 and c==1:
                    if self.mode=='pair_loss':copies=0
                    if self.mode=='overage':lag=275
                    if self.mode=='repeat':copies=2
                for _ in range(copies):self.bus.push(serial,c,stamp+80,stamp+lag+80,flag)
                self.cam.append((serial,c,stamp,stamp+lag,flag,copies))
                if age in (-9999,0,120,600,740,1400,2180,2280) and (t==0 or age!=-9999):
                    self.exposures.append(np.asarray(im))
        self.old=pose
        if t<0:return None
        visual=self.bus.tick(t+80)
        point=sight.marker(self.origin,age)
        # Independent simulated corridor range checks the forward sector and fixed map.
        free=corridor(self.probe_scene,[x,y],goal)
        sensor=bool(free and sight.observe(pose,point))
        if self.mode=='second' and 3420<=age<3460:sensor=False
        heartbeat=t if self.mode!='gpt' or age<340 else self.start+320
        ok=m.sample(t,visual,sensor,heartbeat)
        return instant(x,y,h),gz,visual,sensor,ok

    def confirm(self,t,goal,h):
        older,prior=self.history[t-100]
        snap=render(self.probe_scene,t-100,older)
        if self.mode=='depth':snap['depth_mm'][:]=0
        result=self.probe.check(t,snap,prior,(*goal,h))
        self.geometry.append(dict(ms=t,prior=prior,goal=[*goal,h],result=result))
        self.ranges.append(snap['depth_mm'])
        return result


def trial(job):
    out,scene,terrain,model,mode,limit=job
    sid=scene['id']
    name=f'{sid}_{model}_{terrain}_{mode}'
    folder=out/name
    folder.mkdir()
    counts,tasks=gc.plan(scene)
    w,probe=setup(scene,terrain,model)
    cam=Sensors(scene,mode,803+int(sid[1:]))

    a=gc.Dispatch(name.replace('_','-'),':memory:',counts)
    hook=Adapter(a)
    if mode=='receipt':hook.bad='wrong_id'
    m=Safety()
    q=w.data.qpos
    v=w.data.qvel
    zeros=np.zeros(3)
    cmd=zeros.copy()
    warm=[];events=[];frames=[];checks=[];states=[];controls=[];requests=[];mits=[];replies=[];restarts=[]
    permit=False
    finished=None;last=None;inp=None;idx=0;phase=0;end='timeline';hit=None
    start_stop=None
    for t in range(-3200,0,20):
        _,hit=probe.step(w,cmd)
        require(not hit and not hasattr(probe,'issue'),'warm start')
        warm.append(np.r_[q[:7],v[:6]])
        if t+20<0:cam.update(t+20,w,m,tasks[0][1],False)
    # State in each row precedes its command. Final position is sampled after the last interval.
    urgent=False
    for t in range(0,limit,20):
        station,goal,h,inspect=tasks[idx]
        trigger=(t>=600 and t%200==0 and not inspect and cam.origin is None
                 and hypot(*v[:2])>.135 and dist(goal,q[:2])>.8)
        prior=m.blocked
        prior_fault=m.fault
        est,gz,vision,near_clear,ok=cam.update(t,w,m,goal,trigger)
        hazard=vision['block'] or not near_clear
        if not prior and m.blocked:start_stop=t
        need=not prior and m.blocked or prior_fault is None and m.fault is not None
        prev=tasks[idx-1][1] if idx else scene['start']
        if not m.fault and (gc.deviated(prev,goal,est) or gc.clearance(scene,est[:2])<.67):
            m.trip('route');need=True
        if t%200==0 or need:
            pos=dist(est[:2],goal)
            ang=abs(degrees(gc.wrap(h-gc.heading(est))))
            hook.before(t,m)
            if inspect and last and inp is None and ok and m.stop and not m.blocked and gc.arrived(pos,ang,m.peak,m.spin):
                truth='alarm' if (int(sid[1:])+station)%4==0 else 'normal'
                im=gc.panel(truth,1000+int(sid[1:])*7+station)
                inp=gc.classify(im)
                im.save(folder/f'station{station+1}.png')
                checks.append(dict(ms=t,expected=truth,predicted=inp,station=station+1,action_id=last))
                if inp=='unknown':m.trip('unreadable_panel')
            ready=bool(last and (not inspect or inp in ('normal','alarm')) and phase>=1500 and m.stop
                       and not m.blocked and not hook.review and not m.fault)
            done=False
            if ready:
                loc=cam.confirm(t,goal,h)
                if loc['conflict']:m.trip('localization_conflict')
                elif not loc['allow']:m.trip('geometry_'+loc['reason'])
                elif not gc.arrived(pos,ang,m.peak,m.spin):m.trip('arrival')
                else:done=True
            # Explicit HOLD across any sub-graph break in the clearance clock.
            restarted=m.blocked and m.since is not None and 0<t-m.since<200
            clear=bool(m.clearance and not restarted and not m.fault)
            signal=dict(visible=not vision['unknown'],person=vision['alarm'],occupied=not near_clear,
                        clearance_confirmed=clear,healthy=not m.fault,connected=m.connected)
            r=a.tick(t,cam.settle.stop if m.fault else m.stop,done=done,error_m=pos,error_deg=ang,**signal)
            hook.after(t,r)
            if done:
                replies.append(dict(index=idx,ms=t,measured_m=pos,measured_deg=ang,id=last,
                        accepted=r['status'] in ('STEP_DONE','COMPLETED')))
                last=None
            if m.blocked and r['permit']:
                if m.resumed(t):restarts.append((start_stop,t,m.since))
                else:urgent=True
            require(not (r['status']=='ACCEPTED' and not m.stop),'departure without stopped window')
            events.append(dict(ms=t,requested=idx,signal=signal,stop=m.stop,done=done,em=pos,ed=ang,
                       local_fault=m.fault,operator=hook.operator,**r))
            if r['complete']:end='complete';break
            if r['status']=='REVIEW':
                if finished is None:finished=t;end=m.fault or r['reason']
                if t-finished>=600 and cam.settle.stop:break
                if t-finished>=8000:end='unsettled_after_fault';break
            if r['index']!=idx:idx=r['index'];phase=0;inp=None
            if r['status']=='ACCEPTED':last=r['action_id'];phase=0
            permit=r['permit']
            station,goal,h,inspect=tasks[idx]
            prev=tasks[idx-1][1] if idx else scene['start']
        enabled=bool(permit and ok and not m.fault and not m.blocked and not hook.review)
        desired=gc.approach(est,goal,h,enabled and not inspect and phase==0)
        if enabled and not inspect and any(desired):
            desired=gc.variant.adjust('center',est,goal,h,prev,desired)
        if enabled and not any(desired):phase+=20
        if not enabled:phase=0
        cmd+=np.clip(np.asarray(desired)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
        frames.append((t,idx,est[0],est[1],gc.heading(est),gz,m.stop,m.blocked,
                       m.since if m.since is not None else -1,ok,near_clear,vision['block'],vision['early'],
                       *vision['pair'],vision['serial'],vision['age_ms'],enabled,bool(m.fault),m.connected))
        controls.append(cmd.copy());requests.append(desired)
        if mode=='pulse':
            w.data.xfrc_applied[w.model.body('base_link').id,1]=24. if cam.start is not None and 2400<=t-cam.start<2500 else 0.
        mit,hit=probe.step(w,cmd)
        states.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
        mits.append(mit)
        if hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1.-cos(np.pi/4):
            end='collision' if hit else 'unstable';break
    a.close()
    npz=folder/'trace.npz'
    with npz.open('xb') as f:
        np.savez_compressed(f,warm=warm,plant=states,command=controls,requested=requests,mit=mits,
               axis=w.actor.driver.walk.names,observations=frames,columns=COLUMNS,pairs=cam.cam,
               anchors=cam.anchors,images=cam.exposures,ranges=cam.ranges,forces=probe.load,torques=probe.effort[160:])
    decision=folder/'review.json'
    write(decision,dict(layout=sid,name=name,terrain=terrain,model=model,mode=mode,tasks=tasks,
           events=events,replies=replies,checks=checks,geometry=cam.geometry,restarts=restarts,
           resets=m.resets,start=cam.start,origin=cam.origin,reason=end,hit=hit,unqualified=urgent,
           issue=getattr(probe,'issue',None),fault=m.fault))
    print(name,end,len(replies),len(tasks),cam.start,restarts,len(frames),flush=True)
    return dict(name=name,npz=sha(npz),decision=sha(decision))


def run(out,group,ids):
    allmap={s['id']:s for s in scenes()+extra()+unseen()+layouts()}
    jobs=[]
    for sid in ids:
        if group=='main':
            jobs.extend((out,allmap[sid],'flat',m,'clean',900000) for m in ('sr9','fit1'))
        if group=='stress':
            jobs.extend((out,allmap[sid],terrain,m,'pulse',900000)
                        for m in ('sr9','fit1') for terrain in ('up2','down_band'))
        if group=='fault':
            jobs.extend((out,allmap[sid],'flat',m,mode,900000) for m in ('sr9','fit1') for mode in FAULTS if mode!='pulse')
        if group=="position":jobs.extend((out,allmap[sid],"flat",m,"common",900000) for m in ("sr9","fit1"))
        if group=='pilot':jobs.append((out,allmap[sid],'flat','sr9','clean',900000))
    require(jobs,'empty group')
    out.mkdir()
    write(out/'design.json',dict(tasks=[(s['id'],*a) for _,s,*a in jobs],
          code={k:sha(Path(__file__).with_name(k+'.py')) for k in ['mission','sight','bus','fusion','land','land_camera']}))
    with ProcessPoolExecutor(max_workers=min(10,len(jobs))) as pool:outcome=list(pool.map(trial,jobs))
    write(out/'results.json',outcome)


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
