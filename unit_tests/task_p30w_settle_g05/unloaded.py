"""Torsional support during the transition to stand. No heading input after release."""
import numpy as np
from core_v03.controller import FORE,Q_STAND,DT
from core_v03.settling import hip_reference
from consensus import Consensus
from angle_control import Approach

class Unloaded(Consensus):
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if mode=='stand' and not any(command) and self.weight:
            # Keep the terminal hip law across the transition. Only the
            # fore-aft mode. The gain time comes from the CURRENT MIT packet.
            pos=FORE@(q[:4]-Q_STAND[:4])/4
            ref=FORE@(u[:4,0]-Q_STAND[:4])/4
            tau=np.mean(u[:4,4]/u[:4,3])
            u[:4,0]-=FORE*self.weight*(ref+pos*DT/(DT+tau))
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
        return u

def paired():
    ctrl=Unloaded()
    return (lambda:ctrl),(lambda target:Approach(target,ctrl))
