"""Fail-closed additional veto. This module has no access to simulator truth or command APIs."""
import math
from collections import deque
from .reference import Source
from . import stereo

MS=1_000_000

class Gate:
    def __init__(self,center):
        self.center=center
        self.local,self.eye=Source(),Source()
        self.fault=self.start=self.last=None
        self.history={}
        self.offsets=deque(maxlen=25)
        self.error=self.average=None
        self.seen=0

    def step(self,t,local,eye=None):
        if not self.fault:self.fault=self._check(t,local,eye)
        return self.fault

    def _validate(self,now,packet,name,clock):
        prefix='local_' if name=='odometer' else 'reference_'
        if not isinstance(packet,dict):return prefix+'missing'
        if packet.get('stream')!=name:return 'wrong_stream'
        if packet.get('epoch')!='survey-v1':return 'wrong_epoch'
        times=[packet.get(k) for k in ('sample','generated','received','error')]
        if any(type(k)!=int for k in times):return prefix+'bad_clock'
        reason=clock.step(now*MS,packet.get('seq'),*(v*MS for v in times))
        if reason:return prefix+reason

    def _check(self,t,local,eye):
        if type(t)!=int or (self.last is not None and t-self.last!=20):return 'clock_gap'
        if self.start is None:self.start=t
        self.last=t
        self.error=None
        reason=self._validate(t,local,'odometer',self.local)
        if reason:return reason
        xy=local.get('data')
        if (not isinstance(xy,(tuple,list)) or len(xy)!=2 or
            not all(type(x) in (float,int) and abs(x)<10000 and math.isfinite(x) for x in xy)):return 'bad_xy'
        if local['sample']!=t:return 'local_not_current'
        self.history[t]=tuple(xy)
        self.history.pop(t-200,None)
        if eye is not None:
            reason=self._validate(t,eye,'pair',self.eye)
            if reason:return reason
            prior=self.history.get(eye['sample'])
            if prior is None:return 'unpaired'
            try:pos=stereo.fit(self.center,eye.get('data'))
            except (ValueError,TypeError,ArithmeticError):return 'stereo_invalid'
            dx,dy=pos[0]-prior[0],pos[1]-prior[1]
            self.seen+=1
            self.error=math.hypot(dx,dy)
            self.offsets.append((dx,dy))
            if self.error>.020:return 'mismatch'
            if len(self.offsets)==25:
                self.average=math.hypot(*(math.fsum(v)/25 for v in zip(*self.offsets)))
                if self.average>.0025:return 'offset'
        if not self.seen:
            if t-self.start>=150:return 'missing_reference'
        else:
            reason=self.eye.tick(t*MS)
            if reason:return 'reference_'+reason
