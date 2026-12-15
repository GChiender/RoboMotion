"""Local simulation-only receipt interlock. No session restore or physical adapter."""
import sys,math,json,hashlib
from s2r_cycle import dispatch_cases as dc
from .gate_proof import local
from patrol30.coupled import plan
from s2r_rgb.inputs import require


class ReceiptGate:
    def __init__(self,site,layout,mode,tag):
        require(mode in dc.MODES and type(site) is str and site,'site or model')
        self.last=None
        self.site=site
        self.mode=mode
        counts,tasks=plan(dict(layout,id=site,name=layout['label']))
        self.goals=tuple((x,y,h) for _,(x,y),h,_ in tasks)
        self.digest=hashlib.sha256(json.dumps([site,layout,tasks],sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.d=dc.dispatch.Dispatch(tag+'-'+site+'-'+mode,':memory:',counts)
        self.g=self.d._graph
        self.state=dict(active=None,cursor=0,guard={})
    def close(self):self.d.close()
    @property
    def goal(self):return self.goals[self.state['cursor']]
    def binding(self,t):
        return dict(ms=t,clock='observation',site=self.site,map_route=self.digest,robot='P30W',
                    mission=self.g.key,action=self.state['active'],index=self.state['cursor'])

    def _validate(self,t,ack,pose,stopped):
        """Errors come from the independent pose, never from the success signal."""
        def fail(reason):return reason,None
        if not self.state['active']:return fail('no_active')
        ref=self.binding(t)
        fields={'x','y','yaw','vx','vy','wz'}
        for label,item,source,extra in [('ack',ack,'action_monitor',{'success'}),('pose',pose,'local_pose',fields)]:
            if type(item) is not dict:return fail(label+'_absent')
            if set(item)!=set(ref)|{'source'}|extra:return fail(label+'_schema')
            if item['source']!=source:return fail(label+'_source')
            for k,v in ref.items():
                if type(item[k]) is not type(v) or item[k]!=v:return fail(label+'_'+k)
        if ack['success'] is not True:return fail('not_success')
        if any(type(pose[k]) not in (int,float) or not (-sys.float_info.max<=pose[k]<=sys.float_info.max) for k in fields):
            return fail('malformed_pose')
        if not stopped or math.hypot(pose['vx'],pose['vy'])>.01 or abs(pose['wz'])>.05:
            return fail('not_stopped')
        x,y,h=self.goal
        dist=math.hypot(x-pose['x'],y-pose['y'])
        angle=math.degrees(abs(math.remainder(h-pose['yaw'],math.tau)))
        if dist>.08:return fail('position')
        if angle>5.:return fail('heading')
        return 'fresh',dict(robot='P30W',action_id=ref['action'],success=True,
                            stopped=True,error_m=dist,error_deg=angle)

    def tick(self,t,clear,*,ack=None,pose=None,stopped=True,connected=True,person=False,operator=None):
        require(type(t) is int and t>=0 and all(type(v) is bool for v in (stopped,connected,person)),
                'local observation')
        require(operator in (None,'pause','resume'),'operator')
        m=self.state
        obs=local(clear,self.site,t)
        obs.update(robot='P30W',event_id=f't{t}',kind='obstacle' if obs['occupied'] else 'corridor',t_ms=t,
                   fresh=True,pose_ok=True,depth_ok=True,connected=connected,estop=False,stopped=stopped,person=person)
        fallback='local_timeout' if self.mode=='hybrid' else 'normal'
        models=dc.providers(self.mode,fallback,self.g.key,self.d.steps) if self.last is None else []
        data=dict(obs=obs,models=models,operator=operator)
        guard=m['guard']
        locked=guard.get('blocked',False)
        since=guard.get('clear_since')
        waiting=locked and (since is None or t-since<sys.modules['interlocks'].CLEAR_MS)
        paused=operator=='pause' or (m.get('paused') and operator!='resume')
        reason='idle'
        if m.get('pending_fb') or m.get('fault'):
            reason='quarantine'
            obs['healthy']=False
        elif paused:
            reason='paused'
            obs['visible']=False
        elif not connected or person or not obs['clearance_confirmed']:
            reason='veto'
        elif waiting:
            reason='clearing'
        elif ack is not None or (m.get('suspended') and m['active']):
            reason,feedback=self._validate(t,ack,pose,stopped)
            if feedback is None:
                # All old reports are discarded. Restart the local guard's clear interval.
                obs['visible']=False
            else:
                data['feedback']=feedback
        # No corridor receipt can enter a paused, blocked or faulty ledger.
        self.last=t
        with dc.dispatch.tracing_context(enabled=False):z=self.g.step(data)
        self.state=json.loads(self.g.db.execute('select state from sessions where mission=?',(self.g.key,)).fetchone()[0])
        pending=bool(self.state.get('pending_fb'))
        require(not pending and 'RESUME' not in z['effects'],'unexpected cached approval')
        if z['status'] in ('STEP_DONE','COMPLETED'):
            require(reason=='fresh' and z['feedback']==data['feedback'],'unconfirmed completion')
        return dict(z,pending=pending,proof=reason,forwarded='feedback' in data)
