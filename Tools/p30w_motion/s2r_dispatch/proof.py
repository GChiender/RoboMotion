"""Synthetic asynchronous range queue. The second channel only vetoes."""
from collections import deque
from s2r_settle.receipt_gate import ReceiptGate,dc,require
from s2r_settle.gate_proof import example,local
import json,math


class Range:
    @staticmethod
    def window(points,t,goal):
        return len(points)==26 and all(stamp==t-500+20*i and
                    math.dist(p[:2],goal[:2])<=.08 and
                    abs(math.degrees(math.remainder(p[2]-goal[2],math.tau)))<=5.
                    for i,(stamp,p) in enumerate(points))

    def __init__(self):
        self.stamp=None
        self.recent=None
        self.queue=deque()
        self.records=[]

    def read(self,t,current,on=True):
        if on and t%40==0:
            delay=60 if t%80==0 else 20
            self.queue.append((t+delay,t,current))
        # A simultaneous negative wins this update, even with a newer clear reading.
        veto=False
        while self.queue and self.queue[0][0]<=t:
            arrival,stamp,result=self.queue.popleft()
            veto |= result is not True
            if self.stamp is None or stamp>self.stamp:
                self.stamp,self.recent=stamp,result
        ok=(current is True and self.recent is True and not veto and 0<=t-self.stamp<=100)
        self.records.append((t,self.stamp if self.stamp is not None else -999,int(current is True),
                        int(self.recent is True),int(veto),int(ok)))
        return ok


def qualified(t,monitor,info):
    return bool(monitor.last==t and not monitor.fault and monitor.stop and
        0<=monitor.peak<=.01 and 0<=monitor.spin<=.05 and info and
        info.get('safe_to_continue') is True and info.get('conflict') is False and
        info.get('allow') is True and type(info.get('age_ms')) is int and 0<=info['age_ms']<=150)


class Graph(ReceiptGate):
    """The physical controller runs a single active task. Evidence only advances a measured step."""
    def __init__(self,site,layout,mode,tag,run):
        super().__init__(site,layout,mode,tag)
        self._graph=self.g
        self.run=run
        self.steps=self.d.steps
        self._index=0
        self._active=None
        self.bind=None

    def validate(self,t,cam,mon):
        if not cam.geometry or cam.geometry[-1]['ms']!=t:
            return 'no_frame',None
        fit=cam.geometry[-1]
        if not Range.window(cam.positions,t,self.goal):return 'arrival_window',None
        if tuple(fit['goal'])!=self.goal or not qualified(t,mon,fit['result']):
            return 'unqualified',None
        x,y,h=cam.observed
        vx,vy=mon.dv
        ack=dict(self.bind,ms=t,source='action_monitor',success=True)
        if self.run.case=='stale':ack['ms']-=200
        pd=dict(self.binding(t),source='local_pose',x=x,y=y,yaw=h,vx=float(vx),vy=float(vy),wz=cam.gz)
        return self._validate(t,ack,pd,mon.stop)

    def tick(self,t,stopped,**kw):
        s=self.run
        cam,m=s.camera,s.monitor
        require(cam.now==t and self._index==self.state['cursor'] and not self.state.get('pending_fb'),'sequence')
        start=self._index
        if s.panel.reason:m.trip(s.panel.reason)
        proof='none'
        done=kw['done']
        fb=None
        if done and not m.fault:
            proof,fb=self.validate(t,cam,m)
            if fb is None:m.trip(proof)
            elif self.steps[start]['skill']=='inspect' and not s.panel.consume(t,start,self._active):
                m.trip(s.panel.reason)
        # An interrupted intermediate waypoint needs re-localization here, NOT at the destination.
        g=self.state['guard']
        recovering=(self.state.get('suspended') and g.get('clear_since') is not None
                    and t-g['clear_since']>=2000 and m.releasable(t))
        if recovering:
            x,y,h=cam.observed
            match=cam.confirm(t,(x,y),h)
            if not qualified(t,m,match) or self.bind!=self.binding(self.bind['ms']):
                m.trip('resume_geometry')
            else:proof='relocalized'
        now=bool(not m.fault and cam.clear and not cam.visual['block'] and
                 (not m.blocked or kw['clearance_confirmed']))
        # During uninterrupted travel the guard can be clear even while the robot is moving.
        fix=example(self.site,t) if now else None
        obs=local(fix,self.site,t)
        obs.update(robot='P30W',event_id=f't{t}',kind='corridor' if now else 'obstacle',t_ms=t,
                   fresh=True,pose_ok=not bool(m.fault),depth_ok=True,connected=m.connected,estop=False,
                   stopped=bool(stopped),person=kw['person'],healthy=not bool(m.fault))
        fallback='local_timeout' if self.mode=='hybrid' else 'normal'
        models=dc.providers(self.mode,fallback,self.g.key,self.steps) if self.last is None else []
        tick=dict(obs=obs,models=models)
        if fb and not m.fault and now:
            tick['feedback']=fb
        with dc.dispatch.tracing_context(enabled=False):z=self._graph.step(tick)
        self.state=json.loads(self.g.db.execute('select state from sessions where mission=?',(self.g.key,)).fetchone()[0])
        status=z['status']
        accepted=status in ('STEP_DONE','COMPLETED')
        permit=status in ('ACCEPTED','RUNNING')
        require(not self.state.get('pending_fb') and self.state['cursor']==start+int(accepted),'invalid cursor')
        require(not accepted or (now and fb and proof=='fresh' and z['feedback']==fb),'invalid acceptance')
        require(not permit or now,'permit without evidence')
        if 'RESUME' in z['effects']:
            require(recovering and proof=='relocalized' and start==self.state['cursor'],'unverified resume')
        if self.last is None:
            s.attempts=[v['status'] for v in z['model']['attempts']]
            require(s.attempts==(['TIMEOUT','OK'] if self.mode=='hybrid' else ['OK']),'model attempts')
        self.last=t
        self._active=self.state['active']
        if status=='ACCEPTED':self.bind=self.binding(t)
        if accepted:self.bind=None
        self._index=min(self.state['cursor'],len(self.steps)-1)
        return dict(status=status,reason=z['reason'],index=self._index,permit=permit,complete=status=='COMPLETED',
               action_id=self._active,action=self.steps[self._index].copy(),effects=z['effects'],
               proof=proof,current_clear=now,range_ms=cam.extra.stamp,observation=list(cam.observed),
               observed_peak=m.peak,observed_spin=m.spin,observation_gz=cam.gz,old_action=fb and fb['action_id'])
