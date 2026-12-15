"""Isolated simulation of a confirmed replan after a latched localization fault."""
import math
import random

from patrol30 import dispatch as api
from patrol30.route import clear
from patrol30.body import heading
from s2r_rgb.inputs import require
from s2r_transfer.pose import offset
from s2r_transfer.pose_drift import Stream, estimator

CASES = ('confirmed','missing','bad','unconfirmed','blocked')
FAULT, FIRST, SECOND = 120000,300000,301000


def angle(a,b):
    return abs(math.degrees(math.remainder(a-b,2*math.pi)))


def valid_pair(a,b,prior):
    t,x = a
    u,y = b
    return bool(u-t==1000 and all(math.isfinite(v) for v in [*x,*y,*prior]) and
                math.dist(x[:2],y[:2])<=.030 and angle(x[2],y[2])<=1 and
                all(math.dist(p[:2],prior[:2])<=.10 and angle(p[2],prior[2])<=5 for p in (x,y)))


def segment_error(a,b,p):
    dx,dy = b[0]-a[0],b[1]-a[1]
    f = min(1.,max(0.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/max(dx*dx+dy*dy,1e-12)))
    return math.hypot(p[0]-a[0]-f*dx,p[1]-a[1]-f*dy)


def check_route(scene,tasks,index,pose):
    start = list(pose[:2])
    prev = tasks[index-1][1] if index else scene['start']
    goal = tasks[index][1]
    if segment_error(prev,goal,start)>.10 or not clear(scene,start,goal,.67):
        return False
    for current,next_step in zip(tasks[index:], tasks[index+1:]):
        if not clear(scene,current[1],next_step[1],.80):
            return False
    return True


def authorization(action,idx,proof,tick,token,route_ok,clear_since):
    return bool(action and proof is not None and 0<=tick-proof<60000 and route_ok
                and clear_since is not None and proof<=clear_since<=tick-2000
                and token==(action,idx,proof,tick))


class Reference(Stream):
    """World observations, withheld packets never reach the estimator."""
    def __init__(self,seed,case):
        super().__init__(seed,True)
        self.case = case
        self.extra = random.Random(seed+200000)
        self.used = {}
        self.prior = None
        self.pair_ok = False

    def anchor(self,q,tick):
        sample = super().anchor(q,tick)
        ms = tick*20
        if ms in (120000,180000,240000) or (self.case=='missing' and ms>=FIRST):
            return None
        if ms==SECOND:
            a = self.extra.uniform(-math.pi,math.pi)
            sample = offset(q,.01*math.cos(a),.01*math.sin(a),self.extra.uniform(-.35,.35))
            if self.case=='bad':
                sample[0] += .25
        return sample

    def correction(self,start,first):
        correct = estimator(self.used)(start,first)
        index = 0
        def observe(packet):
            nonlocal index
            t = index*20
            if index in self.references:
                point = self.references[index]
                if t==SECOND and FIRST//20 in self.references:
                    self.pair_ok = valid_pair((FIRST,self.references[FIRST//20]),(t,point),
                                              [*self.prior[:2],heading(self.prior)])
                if t<FAULT or (t>=SECOND and self.pair_ok):
                    self.used[index] = point
            self.prior = correct(packet)
            index += 1
            return self.prior
        return observe


class OperatorEngine(api.engine.Engine):
    """Submit operator actions only through the existing engine tick contract."""
    op = None
    abort = None

    def step(self,tick):
        if self.op:
            tick['operator']=self.op
        if self.abort:
            require('feedback' not in tick and self.op=='reconcile','conflicting receipt')
            tick['feedback']=self.abort
        return super().step(tick)


class Mission(api.Dispatch):
    def __init__(self,name,steps,revision,start):
        self.steps=steps
        self._index=0
        self._active=None
        self.start=start
        self._graph=OperatorEngine(dict(version='1.0', mission_id=name,robot='P30W',revision=revision,
                                        route=steps),':memory:')

    def tick(self,*args,op=None,abort=None,**kwargs):
        self._graph.op,self._graph.abort=op,abort
        r=super().tick(*args,**kwargs)
        r['index']+=self.start
        return r


class Supervisor:
    """No fault reset or cursor rewrite. Close the interrupted mission before submitting its suffix."""
    def __init__(self,scene,counts,tasks,sensor):
        self.scene,self.tasks,self.sensor = scene,tasks,sensor
        self.name=scene['id']+'-body'
        self.steps=api._route(counts)
        self.a=Mission(self.name,self.steps,1,0)
        self.state='initial'
        self.info={}
        self.since=None
        self.last=0

    def tick(self,t,stopped,idx,estimate,done,em,ed,signal):
        now = t//20
        if now in self.sensor.used:
            self.last=t
        fresh=t-self.last<60000
        good=bool(stopped and signal.get('healthy',True) and signal['visible'] and
                  not signal['person'] and signal['clearance_confirmed'])
        if self.state=='initial' and not fresh:
            require(t==FAULT and self.a._active,'unexpected expiry or no active task')
            self.info=dict(fault=t,old=self.a._active,index=idx)
            self.state='review'
        op=abort=proof=token=None
        allowed=False
        if self.state in ('review','cancelling','closed'):
            proof=self.last if self.sensor.pair_ok and fresh and self.last>=SECOND else None
            allowed=bool(proof and good and check_route(self.scene,self.tasks,idx,estimate)
                         and self.sensor.case!='blocked')
            if not allowed:
                self.since=None
            elif self.since is None:
                self.since=t
            if self.state=='review' and t>=SECOND+2200 and self.sensor.case!='unconfirmed':
                if allowed:
                    token=(self.a._active,idx,proof,t)
                if authorization(self.info['old'],self.info['index'],proof,t,token,allowed,self.since):
                    op='cancel'
                    self.info.update(operator_simulated=token,cancel_ms=t,clear_since=self.since)
            elif self.state=='cancelling' and allowed:
                require(self.a._active==self.info['old'] and idx==self.info['index'],'stale task')
                op='reconcile'
                abort=dict(robot='P30W',action_id=self.a._active,success=False,stopped=True,
                           error_m=em,error_deg=ed)
            elif self.state=='closed' and allowed:
                require(idx==self.info['index'] and t==self.info['closed_ms']+200,'stale revision')
                self.a.close()
                self.a=Mission(self.name,self.steps[idx:],2,idx)
                self.state='revision'
                self.info.update(replan_ms=t,replanned_steps=len(self.a.steps),from_pose=list(estimate[:2]))
        result=self.a.tick(t,stopped,done=done,error_m=em,error_deg=ed,pose_ok=fresh,
                           op=op,abort=abort,**signal)
        if op=='cancel':
            require(result['status']=='REVIEW' and not result['permit'],'missing cancellation request')
            self.state='cancelling'
        if op=='reconcile':
            require(result['status']=='CANCELLED' and not result['permit'],'original mission remains active')
            self.state='closed'
            self.info.update(closed_ms=t,cancelled_feedback=abort)
        if self.state in ('review','cancelling','closed'):
            require(not result['permit'] and not result['complete'] and result['index']==idx,'unauthorized')
        return dict(**result,reference_ok=fresh,reference_age_ms=t-self.last,stage=self.state,
                    proof=proof,operator=op,route_ok=allowed)

    def close(self):
        self.a.close()
