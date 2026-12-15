"""Simulated localization and map observations. Contact and sight use the same world."""
from math import hypot,radians,dist
import numpy as np
from s2r_obstruction.world import Rig,packet,gc,instant
from s2r_obstruction.route import augment
from .anchor import Compare
from .source import require

FAULTS=('drift','blind','jitter')
def layer(mode,age):
    if age<400 or mode not in ('late','reopen','blink'):return 0
    if (mode=='blink' and age>=500) or (mode=='reopen' and age>=2600):return 2
    return 1

def pulse(mode,age):
    if not 0<=age<1800:return 0.,0.
    k=min(1.,age/1000.)
    if mode=='jitter':return .01*k,radians(.6)*k
    if mode in ('drift','blind'):return .1*k,radians(3)*k
    return 0.,0.

class Environment(Rig):
    def __init__(self,site,scene,extra,mode):
        self.mode=mode
        self.base=scene
        self.changed=augment(scene,extra)
        self.version=0
        self.timeline=[]
        self.zero=self.origin=None
        self.truth={}
        self.local={}
        self.compare=Compare()
        self.fault=''
        self.samples=[]
        self.ready=False
        self.stop={}
        super().__init__(site,scene,extra,'policy')
    @property
    def geometry(self):return self.changed if self.version==1 else self.base
    def sense(self,update=True):
        super().sense(False)
        if not update:return
        t=self.ms
        x,y,h,g=packet(self.w)
        self.truth[t]=(round(x,2),round(y,2),round(h,3))
        if (self.ready and self.mode in FAULTS and self.origin is None and hypot(*self.cmd[:2])>=.12
            and hypot(x-self.states[-2][0],y-self.states[-2][1])>.0022):
            self.origin=t
        age=t-self.origin if self.origin is not None else -1
        delta,angle=pulse(self.mode,age)
        self.local[t]=(x+delta,y,h+angle)
        self.pose=instant(*self.local[t])
        self.monitor.observe(t,(x+delta,y),g,t,t-5)
        require(not self.monitor.fault,'telemetry')
        stamp=t-100
        msg=None
        if t%100==0 and stamp in self.truth and not (self.mode=='blind' and age>=0):
            msg=(stamp,*self.truth[stamp])
        self.fault=self.compare.fault(t,self.local.get(stamp),msg)
        self.truth.pop(t-120,None)
        self.local.pop(t-120,None)
        if self.zero is not None:
            rev=layer(self.mode,t-self.zero)
            if rev!=self.version:
                self.version=rev
                self.solids(rev==1)
                self.timeline.append([t,rev])
        self.samples.append([t,*self.local[t],g,int(self.monitor.stop),int(bool(self.fault)),self.version,
                *(msg if msg else (-9999,0.,0.,0.))])
    def save(self,folder):
        np.savez_compressed(folder/'trace.npz',state=self.states,control=self.actions,mit=self.mits,sensors=self.samples)
