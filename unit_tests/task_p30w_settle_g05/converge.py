"""Preserve stepping above twice the mid reference and recapture the body at lower speeds."""
from fast_switch import *
from core_v03.controller import ROLL
class Converge(Switch):
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2]<-MID and self.gap:
            self.switch='bridge' if -self.velocity[2]>2*MID else 'pitch'
        return super().step(omega,gravity,q,dq,command,mode)

def job2(k):return inspect(k,Converge)
if __name__=='__main__':
    compare(ROOT/sys.argv[1],sys.argv[3:],int(sys.argv[2]),job2)
