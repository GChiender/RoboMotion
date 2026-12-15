"""Independent synthetic shaft. No scene, image, alarm, motion command, contact or label inputs."""
from dataclasses import replace
from math import exp,expm1,floor
from .witness import Count

TAU_MS=250
NOMINAL_RPM=600
PULSES_PER_TURN=100
CORRUPTIONS=('clean','absence','freeze','stale','copy','foreign','delayed','duplicate','retag')

def shaft(dt,cut=None,tau=TAU_MS):
    """J dw/dt = input - B w. Drive maintains nominal velocity until power loss at cut."""
    if type(dt) is not int or dt<0 or tau<=0 or cut is not None and (type(cut) is not int or cut<0):
        raise ValueError('elapsed ms')
    coast=0 if cut is None else max(dt-cut,0)
    equivalent=dt-coast-tau*expm1(-coast/tau)
    return NOMINAL_RPM*exp(-coast/tau),equivalent*NOMINAL_RPM*PULSES_PER_TURN/60000

def device(cut=None,corruption='clean',location=2,tau=TAU_MS):
    """Physical fault schedule and independent readout fault schedule. Trusted callbacks only."""
    if corruption not in CORRUPTIONS:raise ValueError('fixture')
    def begin(t):
        active=t.station==location
        lost=cut if active else None
        bad=corruption if active else 'clean'
        def poll(now):
            def frame(i,dt):
                if bad=='stale':dt-=101
                stamp=t.issued_ms+dt
                n=floor(shaft(dt,lost,tau)[1])
                if bad=='retag':n=floor(shaft(dt,None)[1])
                return Count(t,f'{t.site}/{t.station}/shaft',i,stamp,stamp+20,n)
            a,b,c=(frame(i,x) for i,x in enumerate((900,1100,1300)))
            if bad=='absence':return ()
            if bad=='freeze':b,c=replace(b,value=a.value),replace(c,value=a.value)
            if bad=='copy':c=replace(c,ticket=replace(t))
            if bad=='foreign':c=replace(c,source='another/1/shaft')
            if bad=='delayed':c=replace(c,rx=c.at+51)
            if bad=='duplicate':c=replace(c,seq=b.seq)
            return a,b,c
        return poll
    return begin
