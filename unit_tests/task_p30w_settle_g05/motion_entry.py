"""State-triggered reference startup. No case ID, timing lookup, simulator truth or surface input."""
import sys,numpy as np
from left_entry import ArcEntry,study,one
from left_states import condition
from bilateral import grid,grid_for
from measure import ROOT,tl,rows
from core_v03.controller import MID

class Moving(ArcEntry):
    features=('roll',)
    selector='high'
    def reset(self):
        super().reset()
        self.trigger='transit'
        self.start='clock'
        self.moves=0
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if np.shape(command)!=(3,) or not np.isfinite(command).all() or any(command[:2]):
            raise ValueError('pure spin only')
        if self.gap and mode=='walk' and command[2]>MID and self.previous_request>MID:
            active=self.velocity[2]<=1e-8 and omega[2]>2*MID
            self.trigger='slow' if active else 'transit'
            self.start='slow' if active else 'clock'
            self.moves+=int(active)
        return super().step(omega,gravity,q,dq,command,mode)

def affected(label):
    return [('step',float(r['mu']),1.3,int(r['n']),int(r['g']),1,150)for r in rows(ROOT/'left_states.csv')if condition(label,r)]
def inputs(name):
    if name in ('high_return','moving','mid'):return affected('high' if name=='high_return'else name)
    return grid_for(name)
if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    if sys.argv[3]=='compare':
        study(dest,sys.argv[5:],affected(sys.argv[4]),int(sys.argv[2]),func=one)
    else:
        grid.RawTurn=Moving
        grid.inputs=inputs
        grid.run(dest,sys.argv[3:],int(sys.argv[2]))
