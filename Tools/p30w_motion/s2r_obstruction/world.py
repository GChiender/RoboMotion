"""State at row i is before MIT[i]. No ONNX or MuJoCo resets on reroute."""
import numpy as np
from math import dist,degrees,hypot
from s2r_jointloop.mission import setup,packet,gc,instant,Conservative
from .source import require,model
from s2r_mission.controller import Terminal
from .route import augment

class Rig:
    def __init__(self,site,s,extra,arm="baseline"):
        self.terminal=Terminal(model(arm))
        self.choices=[]
        self.w,self.driver=setup(dict(augment(s,extra),id=site),'flat','fit1')
        self.monitor=Conservative(True)
        self.extra=[self.w.model.geom('room_'+str(4+len(s['boxes'])+i)).id for i in range(len(extra))]
        self.switch=None
        self.solids(False)
        self.ms=-3200
        self.states=[]
        self.actions=[]
        self.mits=[]
        self.cmd=np.zeros(3)
        self.hit=None
        self.sense(False)
        for _ in range(160):self.step()
        require(self.monitor.stop,'warm up')
    def solids(self,on):
        for i in self.extra:
            self.w.model.geom_contype[i]=2 if on else 0
            self.w.model.geom_conaffinity[i]=7 if on else 0
        if on:
            require(self.switch is None,'duplicate map event')
            self.switch=len(self.states)-1
    def sense(self,update=True):
        w=self.w
        q,v=w.data.qpos,w.data.qvel
        self.states.append(np.concatenate((q[:7],v[:6],q[w.qi],v[w.vi],[gc.heading(q)])))
        if update:
            x,y,h,g=packet(w)
            self.pose=instant(x,y,h)
            self.monitor.observe(self.ms,(x,y),g,self.ms,self.ms-5)
            require(not self.monitor.fault,'monitor')
    def step(self,req=(0.,0.,0.),idx=-1):
        self.cmd+=np.clip(np.asarray(req)-self.cmd,[-.02,-.02,-.04],[.02,.02,.04])
        self.actions.append([self.ms,idx,*self.cmd,*req])
        mit,self.hit=self.driver.step(self.w,self.cmd)
        self.mits.append(mit)
        self.ms+=20
        self.sense()
        if self.hit:raise RuntimeError(f'contact {self.hit} @ {self.ms}')
    def idle(self,n=200):
        require(n%20==0,'step')
        for _ in range(n//20):self.step()
    def measure(self,item):
        e=dist(self.pose[:2],item['end'])
        a=abs(degrees(gc.wrap(item['yaw']-gc.heading(self.pose))))
        m=self.monitor
        return [e,a,m.peak,m.spin]
    def follow(self,idx,item):
        start=self.ms
        hold=0
        while self.ms-start<29800:
            p=self.pose
            goal,h=item['end'],item['yaw']
            desired=gc.approach(p,goal,h,not hold and item['step']['skill']!='inspect')
            active=not hold and item['step']['skill']!='inspect'
            desired=self.terminal.tick(*p[:2],gc.heading(p),goal,h,desired,active)
            if self.terminal.decision is not None:
                vec,valid,gains=self.terminal.decision
                self.choices.append(dict(ms=self.ms,idx=idx,action=self.terminal.action,
                     eligible=bool(valid),state=vec.tolist(),gain=gains.tolist()))
            if any(desired):
                desired=gc.variant.adjust('center',p,goal,h,item['start'],desired)
            else:hold+=20
            self.step(desired,idx)
            if hold>=1500 and self.monitor.stop and self.ms%200==0:
                return self.measure(item)
            if self.ms%200==0 and self.ms-start<29800:require(self.heartbeat()=="RUNNING","tick failure")
        return None
    def save(self,folder):
        np.savez_compressed(folder/'trace.npz',state=self.states,control=self.actions,mit=self.mits)
