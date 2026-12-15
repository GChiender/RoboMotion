"""A causal choice of existing handoff duration; no pose or task input."""
import numpy as np
from s2r_coasting import blend

SPLIT=.025


def choose(mode,gz):
    if mode not in ('split','even') or not np.isfinite(gz):
        raise ValueError('mode or gyro')
    return 6 if mode=='even' or abs(gz)<=SPLIT else 12


class Rule:
    def __init__(self,mode):
        self.mode=mode
        self.mix=blend.Blend(12)
        self.moving=False

    def update(self,zero,cap,gz,raw):
        if zero and self.moving:
            self.mix.n=choose(self.mode,gz)
        self.moving=not zero
        return self.mix.update(zero,cap,raw)


def attach(world,mode,log):
    call=world.actor.step
    rule=Rule(mode)
    cap=False
    def act(omega,down,q,v,cmd):
        nonlocal cap
        y=call(omega,down,q,v,cmd)
        raw=y[:12,0].copy()
        zero=bool(np.max(abs(cmd))<=1.e-10)
        cap=bool(zero and (cap or np.max(abs(q[-4:]))>=12.49))
        changed=rule.update(zero,cap,float(omega[2]),raw)
        log.append((raw,float(omega[2]),rule.mix.n))
        if changed is raw:return y
        result=y.copy()
        result[:12,0]=changed
        return result
    world.actor.step=act
