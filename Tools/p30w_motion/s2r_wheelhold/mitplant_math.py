"""Integer nanosecond delivery of real commands and frozen simulated commands."""
import numpy as np
from s2r_prefix.edge_probe import held

MS=1_000_000
ARMS=('frozen','mit','legs','wheels','shared')


def raw_hold(tt,tx,u,lag):
    if not len(tx) or not len(tt) or np.any(np.diff(tx)>4*MS) or tx[-1]<tt[-1]:
        raise ValueError('MIT gap or insufficient support')
    if tx[0]>tt[0]-max(lag) or not np.isfinite(u).all():
        raise ValueError('unbracketed initial target')
    return held(tx,u,tt,lag)


def swap(tt,tx,u,lag,sim,arm,on):
    if arm not in ARMS or sim.shape!=(len(tt),16,6) or not np.isfinite(sim).all():
        raise ValueError('unknown branch or malformed command')
    if arm=='frozen':
        return sim.copy()
    real=raw_hold(tt,tx,u,lag)
    if arm=='shared':
        ix=tx.searchsorted(tt[:,None]-lag,'right')-1
        use=tx[ix]>=on
    else:
        col=np.arange(16)
        use={'mit':col>=0,'legs':col<12,'wheels':col>=12}[arm]
    return np.where(use[...,None],real,sim)


PROBES=('jump','hold','delta','wheel_fx','leg_fx')
def probe(tt,tx,u,lag,sim,arm,on):
    """Swap only after a board command published at or after SE2 has arrived."""
    if arm not in PROBES or tt[0]>=on or tx[0]>=on or tt[-1]<on:
        raise ValueError('unbracketed swap or arm')
    measured=raw_hold(tt,tx,u,lag)
    switch=tx[tx.searchsorted(tt[:,None]-lag,'right')-1]>=on
    old=u[tx.searchsorted(on)-1]
    output=np.broadcast_to(old,measured.shape).copy()
    if arm!='jump':
        output[:,:12,0]=sim[tt.searchsorted(on)-1,:12,0]
        if arm in ('delta','leg_fx'):
            output[:,:12,0]+=measured[:,:12,0]-old[:12,0]
        if arm in ('delta','wheel_fx'):
            output[:,12:]=measured[:,12:]
    return np.where(switch[:,:,None],output,sim)

def order(names,expected):
    # Board legs FL RL FR RR; simulated groups hip thigh calf wheel in FL FR RL RR order.
    ix=[0,8,4,12,1,9,5,13,2,10,6,14,3,11,7,15]
    if len(names)!=16 or len(set(names))!=16 or [names[j] for j in ix]!=list(expected):
        raise ValueError('axis permutation')
    return ix


def event(t,values,on,end,limit,threshold=.05):
    from s2r_station.timing_math import response
    return response(t,np.abs(values)*(.05/threshold),on,end,limit*MS)
