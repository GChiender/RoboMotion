"""Causal joint target handoff in the offline model."""
import numpy as np
LENGTH={'short':3,'even':6,'long':12}

class Blend:
    def __init__(self,n):
        if type(n)!=int or n not in LENGTH.values():raise ValueError('duration')
        self.n=n
        self.last=None
        self.t=0
    def update(self,zero,cap,raw):
        if raw.shape!=(12,) or not np.isfinite(raw).all():raise ValueError('invalid position')
        if not zero:
            self.last=raw.copy()
            self.t=0
            return raw
        if self.last is None:return raw
        if not cap or self.t==0 and np.max(abs(raw[:4]-self.last[:4]))<.20:
            self.last=None
            return raw
        self.t+=1
        if self.t>=self.n:
            self.last=None
            return raw
        return self.last+(raw-self.last)*(self.t/self.n)

def attach(world,n,history):
    # Interpolate the simulation policy output before the independent wheel-only hold.
    # The wheel-only implementation and its leg identity assertion stay unchanged.
    actor=world.actor.step
    mix=Blend(n)
    cap=False
    def command(omega,down,q,v,cmd):
        nonlocal cap
        raw=actor(omega,down,q,v,cmd)
        zero=bool(np.max(abs(cmd))<=1e-10)
        cap=bool(zero and (cap or np.max(abs(q[-4:]))>=12.49))
        history.append(raw[:12,0].copy())
        changed=mix.update(zero,cap,history[-1])
        if changed is history[-1]:return raw
        out=raw.copy()
        out[:12,0]=changed
        return out
    world.actor.step=command
