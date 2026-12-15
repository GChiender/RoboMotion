"""Closed-loop offline patrol. The scene supplies simulated observations, not completion events."""
import csv,gzip,hashlib,json,math,random
from math import dist,hypot,sin,cos,radians,degrees,atan2,pi
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
from PIL import Image,ImageDraw
from .dispatch import Dispatch
from .route import clearance,itinerary,clear

BASE=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
CASES={'nominal':'正常巡检','drift':'附着与延迟扰动','cross':'行人横穿与短遮挡','combined':'横穿叠加扰动',
       'blocked':'持续占道','link':'调度链路中断','camera':'巡点图像遮挡','pose':'定位失效'}
NORMAL=('nominal','drift','cross','combined')
HEADERS=('ms','x','y','yaw_rad','velocity','omega','linear_request','yaw_request','clearance_m','person_gap_m')

def wrap(x):return (x+pi)%(2*pi)-pi

def panel(state,seed,cover=False):
    """A small synthetic status panel with jitter and lighting variation."""
    rng=random.Random(seed)
    w,h=192,116
    img=Image.new('RGB',(w,h),(26,39,50))
    draw=ImageDraw.Draw(img)
    dx,dy=rng.randint(-7,7),rng.randint(-4,4)
    brightness=rng.uniform(.54,1.)
    draw.rounded_rectangle((17+dx,11+dy,175+dx,105+dy),6,fill=(168,182,185),outline=(7,16,29),width=2)
    for i,color in enumerate([(20,239,115),(248,50,28)]):
        on=state==('normal','alarm')[i]
        x=59+dx+74*i;y=56+dy
        rgb=tuple(int(v*brightness+rng.randint(0,5)) for v in color) if on else (49,59,65)
        draw.ellipse((x-23,y-23,x+23,y+23),fill=(17,24,30))
        draw.ellipse((x-18,y-18,x+18,y+18),fill=rgb)
        draw.line((x-15,86+dy,x+15,86+dy),fill=(55,74,80),width=3)
        draw.ellipse((x-11,y-12,x-5,y-6),fill=(191,205,209))
    if cover:draw.rectangle((2,16,190,88),fill=(70,71,72))
    return img

def classify(image):
    if image is None or image.size!=(192,116):return 'unknown'
    pixels=list(image.resize((48,29)).get_flattened_data())
    green=sum(g>81 and g>1.6*r and g>1.35*b for r,g,b in pixels)
    red=sum(r>81 and r>1.6*g and r>1.35*b for r,g,b in pixels)
    if green>=30 and red<5:return 'normal'
    if red>=30 and green<5:return 'alarm'
    return 'unknown'

@lru_cache(None)
def models():
    raw=(BASE/'转向模型/model_v2.json').read_bytes()
    card=json.loads((BASE/'运动策略/policy.json').read_text())
    if hashlib.sha256(raw).hexdigest()!=card['model_sha256']:raise ValueError('model changed')
    return json.loads(raw),card['params']

class Plant:
    """20 ms SE(2) integration, measured yaw response, assumed linear response."""
    def __init__(self,start,seed,stress=False):
        self.p=list(start);self.yaw=self.v=self.omega=self.memory=0.
        self.model,self.theta=models()
        self.taps=[self.model[k] for k in ['positive','negative']]
        self.window=[(0.,self.taps[0])]*30
        rng=random.Random(seed)
        self.tau=rng.uniform(.21,.32) if stress else .15
        self.gain=rng.uniform(.84,.96) if stress else 1.
        self.rotation=rng.uniform(.92,1.08) if stress else 1.
        self.lag=[(0.,0.)]*(2 if stress else 0)
        self.rest=50

    def request(self,target,heading,permitted):
        if not permitted:
            self.memory=0.
            return 0.,0.
        x,y=self.p;d=dist(target,self.p)
        bearing=atan2(target[1]-y,target[0]-x)
        turning=wrap((bearing if d>.12 else heading)-self.yaw)
        # The frozen CEM controller is evaluated every 100 ms.
        kp,kd,km,deadband=self.theta
        residual=turning-kd*self.omega-km*self.memory
        z=0. if abs(residual)<=deadband else max(-1.,min(1.,kp*residual))
        if abs(turning)<radians(2.5) and abs(self.omega)<.12:z=0.
        self.memory=(self.memory+z)*.5
        # Slow near the goal. Do not drive forward into a large heading discrepancy.
        v=0. if d<=.045 or abs(wrap(bearing-self.yaw))>.24 else min(.2,1.7*(d-.02))
        return v,z

    def step(self,v,z):
        self.lag.append((v,z))
        v,z=self.lag.pop(0)
        k=int(z<0);keys=self.model['knots']
        values=[0.,0.,self.model['anchors'][k],.54,1.]
        i=min(3,bisect_right(keys,abs(z))-1)
        u=values[i]+(values[i+1]-values[i])*(abs(z)-keys[i])/(keys[i+1]-keys[i])
        self.window.insert(0,(math.copysign(u,z),self.taps[k]))
        self.window.pop()
        self.omega=self.rotation*sum(a*row[j] for j,(a,row) in enumerate(self.window))
        self.v+=(self.gain*v-self.v)*(1-math.exp(-.02/self.tau))
        mid=self.yaw+.01*self.omega
        self.p=[self.p[0]+.02*self.v*cos(mid),self.p[1]+.02*self.v*sin(mid)]
        self.yaw=wrap(self.yaw+.02*self.omega)
        self.rest=self.rest+1 if abs(self.v)<.005 and abs(self.omega)<.035 else 0

def plan(scene):
    legs=itinerary(scene);start=scene['start'];tasks=[]
    for i,leg in enumerate(legs):
        for p in leg:
            heading=atan2(p[1]-start[1],p[0]-start[0])
            tasks.append((i,p,heading,False))
            start=p
        if i<3:tasks.append((i,p,heading,True))
    return list(map(len,legs)),tasks

def simulate(scene,case,out):
    if case not in CASES:raise ValueError(case)
    counts,tasks=plan(scene)
    job=scene['id']+'-'+case
    seed=int(scene['id'][1:])*100+list(CASES).index(case)
    plant=Plant(scene['start'],seed,case in ('drift','combined'))
    agent=Dispatch(job,':memory:',counts)
    poses=[];events=[];checks=[];sent=[]
    idx=0;done=False;started=None;person_pos=None;trigger_at=None;trigger_pos=None
    first_stop=None;stop_dist=None;safe_after=None;resume=None;success=False
    forbidden=0;min_space=99.;min_person=99.;fault=None;rest_at=None
    status='';reason='';observed=None
    for t in range(0,900_000,200):
        i,target,h,inspection=tasks[idx]
        stopped=plant.rest>=10
        em=dist(target,plant.p);ed=abs(degrees(wrap(h-plant.yaw)))
        # Choose the disturbance clock once, while physically moving. Camera loss requires a reached site.
        if trigger_at is None and (case not in ('nominal','drift','camera') and plant.v>.15 or case=='camera' and inspection and started is not None):
            trigger_at=t;trigger_pos=plant.p.copy()
            person_pos=(plant.p[0]+1.16*cos(plant.yaw),plant.p[1]+1.16*sin(plant.yaw),plant.yaw)
        age=t-trigger_at if trigger_at is not None else -1
        cross=case in ('cross','combined')
        truth=cross and 0<=age<2200
        blocked=case=='blocked' and age>=0
        hidden=truth and 600<=age<1000
        active=age>=0
        if cross and age==2200:safe_after=t
        if inspection and started is not None and not done and observed is None and stopped and em<=.08 and ed<=5:
            expected='alarm' if (int(scene['id'][1:])+i)%4==0 else 'normal'
            image=panel(expected,seed*11+i,case=='camera')
            observed=classify(image)
            file=job+f'-{i+1}.png'
            image.save(out/file)
            checks.append(dict(ms=t,station=i+1,file=file,result=observed,truth=expected,position=plant.p.copy(),error=em))
        camera_lost=observed=='unknown'
        # A separate simulated range channel sees the swept disk to the next braking point.
        distance=min(.30,em)
        ahead=[a+(b-a)*distance/max(em,1.e-6) for a,b in zip(plant.p,target)]
        range_ok=clear(scene,plant.p,ahead,.60)
        if cross and active:
            offset=(age-1100)*.00085
            range_ok=range_ok and abs(offset)>.84
        if blocked:range_ok=False
        obs=dict(person=truth and not hidden,visible=not hidden and not camera_lost,occupied=blocked,
                 connected=not(case=='link' and active),pose_ok=not(case=='pose' and active),
                 clearance_confirmed=range_ok)
        result=agent.tick(t,stopped,done=done,error_m=em,error_deg=ed,**obs)
        if done:sent.append((idx,t,em,ed,result['action_id']))
        status=result['status'];reason=result['reason'];permit=result['permit']
        if status=='ACCEPTED':started=t
        if result['index']!=idx:
            if not done or result['index']!=idx+1:raise RuntimeError('unexpected cursor')
            idx=result['index'];observed=None;started=None
        if safe_after is not None and permit and resume is None:resume=t-safe_after
        if status=='REVIEW' and fault is None:fault=t
        events.append(dict(ms=t,truth_person=truth,observations=obs,done=done,stopped=stopped,
                           error_m=em,error_deg=ed,**result))
        if result['complete']:
            success=True;break
        if fault is not None and t-fault>=1000 and stopped:break
        done=False
        for k in range(10):
            if k%5==0:v,z=plant.request(target,h,permit and not inspection)
            if (not permit or truth or blocked or camera_lost or not obs['connected'] or not obs['pose_ok']) and (v or z):
                forbidden+=1
            plant.step(v,z)
            now=t+(k+1)*20
            space=clearance(scene,plant.p)
            min_space=min(space,min_space)
            gap=None
            if truth:
                px,py,angle=person_pos
                offset=(now-trigger_at-1100)*.00085
                gap=hypot(plant.p[0]-px+sin(angle)*offset,plant.p[1]-py-cos(angle)*offset)-.24
                min_person=min(min_person,gap)
            if active and first_stop is None and plant.rest>=10:
                first_stop=now-trigger_at;stop_dist=dist(plant.p,trigger_pos)
            poses.append((now,*plant.p,plant.yaw,plant.v,plant.omega,v,z,space,gap))
        if permit and started is not None and t+200-started>=400 and plant.rest>=10:
            arrived=dist(plant.p,target)<=.072 and abs(degrees(wrap(plant.yaw-h)))<=4.8
            done=arrived and (not inspection or observed in ('alarm','normal'))
    if case=='nominal':
        agent.snapshot(out/(job+'.db'))
    agent.close()
    contact=min(min_space,min_person)<=.586
    arrived=dist(scene['start'],plant.p)
    expected=case in NORMAL
    audit=(len(sent)==len(tasks) and len(checks)==3 and all(x['result']==x['truth'] for x in checks)
           and len({x[4] for x in sent})==len(tasks) and arrived<=.08)
    guard=(case not in ('cross','combined') or (resume is not None and resume>=2000 and first_stop is not None))
    wanted={'blocked':'action_timeout','camera':'action_timeout','link':'lost_connected','pose':'lost_pose_ok'}
    if expected:ok=success and audit and guard
    else:ok=not success and status=='REVIEW' and reason==wanted[case] and first_stop is not None and stopped
    row=dict(id=scene['id'],case=case,seed=seed,job=job,passed=bool(ok and not contact and not forbidden),
        complete=success,status=status,reason=reason,contact=contact,forbidden=forbidden,
        count=len(tasks),receipts=len(sent),checks=len(checks),observations=checks,ms=t,clearance_m=min_space,
        home_error_m=arrived,trigger_ms=trigger_at,stop_ms=first_stop,stop_dist_m=stop_dist,
        resume_after_clear_ms=resume,person_clearance_m=min_person-.586 if min_person<99 else None,
        parameters=dict(linear_gain=plant.gain,linear_tau_s=plant.tau,yaw_gain=plant.rotation,lag_ms=len(plant.lag)*20))
    with gzip.open(out/(job+'.json.gz'),'xt') as f:
        json.dump(dict(result=row,events=events,columns=HEADERS,trace=poses,receipts=sent,tasks=tasks),f,separators=(',',':'),allow_nan=False)
    return row
