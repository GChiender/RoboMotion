"""Local simulation-only receipt interlock. No session restore or physical adapter."""
import sys,math,json,hashlib
from s2r_cycle import dispatch_cases as dc
from .gate_proof import local
from patrol30.coupled import plan
from s2r_rgb.inputs import require


class ReceiptGate:
    def __init__(self,site,layout,mode,tag):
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
    def tick(self,t,clear,*,ack=None,pose=None,stopped=True,connected=True,person=False):
        obs=local(clear,self.site,t)
        obs.update(robot='P30W',event_id=f't{t}',kind='corridor',t_ms=t,fresh=True,pose_ok=True,depth_ok=True,
                   connected=connected,estop=False,stopped=stopped,person=person)
        models=dc.providers(self.mode,'normal',self.g.key,self.d.steps) if t==0 else []
        data=dict(obs=obs,models=models)
        if ack:
            data['feedback']=dict(robot='P30W',action_id=self.state['active'],success=True,stopped=stopped,
                                  error_m=.02,error_deg=1.)
        with dc.dispatch.tracing_context(enabled=False):z=self.g.step(data)
        self.state=json.loads(self.g.db.execute('select state from sessions where mission=?',(self.g.key,)).fetchone()[0])
        return dict(z,pending=bool(self.state.get('pending_fb')))
