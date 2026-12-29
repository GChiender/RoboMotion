"""Distinguish a running clock from the quiet-stand restart cutoff in the raw stress harness."""
from recover_diag import Stabilize,ROOT,inspect,np,analyze,compare,DT,MID,_smooth,hip_reference,project_calf
from return_pose import tricky
import sys
class Switch(Stabilize):
    switch='bridge'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        if command[2]<-MID and self.gap and self.previous_request<-MID and mode=='walk' and not any(command[:2]):
            speed=-self.velocity[2]
            self.pair='p-pole' if speed<1.e-8 else 'pole-pole'
            if speed>MID and speed<.9-1.e-9:
                code=self.switch
                if code.startswith('bridge')and speed>=.7-1e-8:
                    self.motion_ticks=1;self.energy=0.;self.gap=0
                if code.startswith('coast')and speed>=.7-1e-8:
                    self.gap=0
                if code in ('hip','passive','none'):self.pair='off-off'
                if code=='flat':self.pair='p-off'
                if code=='pitch':self.pair='off-pole'
                if code=='rate':self.pair='d-off'
                if code=='gravity':self.pair='off-p'
                if code=='roll':self.pair='pole-off'
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.motion_ticks and self.switch.endswith('guard'):
            u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
            u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def probe(job):
    name,key=job;Switch.switch=name
    return dict(label=name,**inspect(key,Switch))

def job(k):return inspect(k,Switch)
if __name__=='__main__':
    if sys.argv[2]=='wide':
        Switch.switch=sys.argv[3]
        compare(ROOT/sys.argv[1],sys.argv[4:],10,job)
    else:
        names=sys.argv[2:]if sys.argv[2]!='test' else 'bridge bridge_guard coast none flat pitch rate gravity roll'.split()
        keys=[('step',.9,-1.3,n,g,1,150)for n in range(155,166) for g in (5,6,7)]
        analyze(ROOT/sys.argv[1],names,keys,7,probe)
