"""A torsional preview requires a persistent sign across two measured samples."""
from angle_control import Spin,Approach
import numpy as np

class Consensus(Spin):
    def reset(self):
        super().reset()
        self.previous_skew=0.
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        x=self.hip_forecast
        self.hip_forecast=.75*np.sign(x)*max(0.,min(abs(x),np.sign(x)*self.previous_skew))
        self.previous_skew=x
        return u

def paired():
    c=Consensus()
    return (lambda:c),(lambda target:Approach(target,c))
