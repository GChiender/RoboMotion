"""Compile one typed offline mission. Authorizations never cross a plan revision."""
from math import dist,atan2
from itertools import pairwise
from patrol30.dispatch import engine,tracing_context
from s2r_endtour.atlas_agent import LABELS
from s2r_endtour.atlas import Plan,augment,near,RADIUS,EPS,route_length
from .source import partition,require

def replacement(scene,first,todo):
    graph=Plan(scene)
    plan=graph.best(first,todo)
    if plan:return dict(plan,order=list(plan['order']))
    leg=graph.path(first,0)
    return dict(legs=[leg],order=[],distance=route_length(leg)) if leg else None

def compile_route(plan):
    out=[]
    for n,leg in zip([*plan['order'],0],plan['legs'],strict=True):
        for a,b in pairwise(leg):
            h=atan2(b[1]-a[1],b[0]-a[0])
            for p in partition(a,b):
                target=LABELS[n] or 'narrow_1'
                out.append(dict(station=n,start=a,end=p,yaw=h,step=dict(skill='navigate',target=target)))
                a=p
        if n:out.append(dict(station=n,start=a,end=a,yaw=h,step=dict(skill='inspect',target=target)))
    out[-1]['step']=dict(skill='return_home')
    require(len(out)<=48,'route size')
    return out

class Job:
    def __init__(self,key,plan,events):
        self.route=compile_route(plan)
        self.steps=[r['step'] for r in self.route]
        self.flow=engine.Engine(dict(version='1.0',mission_id=key,robot='P30W',revision=1,route=self.steps))
        self.events=events
        self.active=None
    def close(self):self.flow.close()
    def tick(self,clock,stopped,*,block=False,cancel=False,observed=False,report=None):
        obs=dict(robot='P30W',event_id=f't{clock}',kind='obstacle' if block else 'corridor',t_ms=clock,
            fresh=True,pose_ok=True,depth_ok=True,visible=True,person=False,occupied=block,
            healthy=True,connected=True,estop=False,stopped=bool(stopped))
        if observed:obs.update(clearance_confirmed=True,clearance_observed_ms=clock,
                clearance_source='corridor_range',clearance_clock='observation')
        post=dict(obs=obs,models=[dict(name='local_rules',reply=dict(version='1.0',robot='P30W',
           request_id=f'{self.flow.key}:0:0:t{clock}',decision='EXECUTE',steps=self.steps))])
        if cancel:post['operator']='cancel'
        if report is not None:
            post['feedback']=dict(robot='P30W',action_id=self.active,success=True,stopped=bool(stopped),
                                  error_m=report[0],error_deg=report[1])
        with tracing_context(enabled=False):r=self.flow.step(post)
        status=r['status']
        if status=='ACCEPTED':
            require(stopped and not block and r['adapter']=='sim_wheel_legged' and not self.active and
                    r['action']==self.steps[r['cursor']] and 'EXECUTE' in r['effects'],'grant')
            self.active=r['action_id']
        else:require('EXECUTE' not in r['effects'],'extra grant')
        if status in ('HOLD','CANCELLED'):require('STOP' in r['effects'],'missing stop')
        self.events.append(dict(ms=clock,job=self.flow.key,status=status,reason=r['reason'],cursor=r['cursor'],
              active=self.active,report=report,block=block,ok=observed,stopped=bool(stopped),hash=engine.footprint(post)))
        if report is not None:
            require(r['feedback']==post['feedback'],'receipt mismatch')
            self.active=None
        return status
