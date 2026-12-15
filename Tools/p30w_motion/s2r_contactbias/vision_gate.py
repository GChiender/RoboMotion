from dataclasses import dataclass
import numpy as np
from s2r_hipphase.frame_delay import require
from s2r_hipphase.guard_depth import observe

@dataclass(frozen=True)
class Image:
    scope:str
    view:str
    capture:int
    hw:int
    seq:int
    ready:int
    data:np.ndarray

class Guard:
    """One previously approved lease. Arrival deadline is per source, not per poll."""
    def __init__(self,scope,start,offsets,shapes,policy='clock',origin=None):
        require(policy in ('clock','clock2','relay','pixels') and type(scope) is str and scope.strip() and
                type(start) is int and start>=40 and offsets.get('a')==0,'lease')
        require(all(k in ('a','b') and k in shapes and type(d) is int and 0<=d<20
                    for k,d in offsets.items()),'offset')
        self.origin=dict.fromkeys(offsets,0) if origin is None else dict(origin)
        require(all(type(self.origin.get(v)) is int for v in offsets),'counter reference')
        self.policy=policy
        self.offsets=offsets
        self.scope=scope
        self.mask={k:np.ones(shapes[k],bool) for k in offsets}
        self.t=start
        self.last={}
        self.reason=''
        self.stop=-1
        self.view=''
        self.capture=-1

    def _read(self,k,cap,img):
        if type(img) is not Image or type(img.ready) is not int or img.ready>self.t:return 'missing'
        if type(img.scope) is not str or type(img.view) is not str or img.scope!=self.scope or img.view!=k:return 'identity'
        if type(img.capture) is not int or img.capture!=cap:return 'stamp'
        if not cap<=img.ready<=cap+20:return 'late'
        if self.policy in ('clock','clock2'):
            limit=2 if self.policy=='clock2' else 0
            if (type(img.hw) is not int or type(img.seq) is not int or
                abs(img.hw-cap)>limit or img.hw>img.ready or
                img.seq!=self.origin[k]+cap//20):return 'frozen'
        if type(img.data) is not np.ndarray:return 'unknown'
        if self.policy=='pixels':
            repeated=k in self.last and np.array_equal(img.data,self.last[k])
            self.last[k]=img.data.copy()
            if repeated:return 'repeated'
        result,_=observe(self.mask[k],img.data)
        return '' if result=='clear' else result

    def advance(self,t,packets,*,revision=0,valid=True):
        require(type(t) is int and t>self.t,'clock')
        failed=t!=self.t+20
        self.t=t
        if self.stop>=0:return 'hold'
        if type(revision) is not int or revision!=0 or valid is not True:
            self.reason='revoked'
            self.stop=t
            return 'stop'
        for view,lag in self.offsets.items():
            cap=t-20-lag
            err='clock' if failed else self._read(view,cap,packets.get(view))
            if err:
                self.reason,self.view,self.capture,self.stop=err,view,cap,t
                return 'stop'
        return 'continue'
