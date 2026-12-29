"""No additional yaw target. Test energy-dissipating feedback at zero request only."""
from duration import ROOT,dev,compare,common,problem
from core_v03.controller import FORE,Q_STAND,DT,SIDE,ROLL,TRACK,_smooth,LOW
from core_v03.settling import hip_reference
from stress_spin import differential
from consensus import Consensus
from angle_control import Approach,Spin
from settle import Plan
import sys,numpy as np

def make(label):
    motion,law=label.split('_')
    class Brake(Consensus if motion=='paired' else Spin):
        def step(self,omega,gravity,q,dq,command,mode='walk'):
            u=super().step(omega,gravity,q,dq,command,mode)
            if mode=='stand' and not any(command) and self.weight:
                rate=omega[2]
                s=self.weight
                if law=='light':s*=-.5
                if law=='early':s*=self.blend
                if law=='late':s*=1.-self.blend
                if law=='weak':s*=.5
                if law=='full':s*=2.
                if law=='triple':s*=3.
                if law=='fast':s*=_smooth(abs(rate)/LOW)
                if law=='slow':s*=1.-_smooth(abs(rate)/LOW)
                if law=='absolute':s=0.
                if law in ('fore','hip','hold','rest','zero','blend','derivative'):
                    pos=FORE@(q[:4]-Q_STAND[:4])/4
                    speed=FORE@dq[:4]/4
                    ref=FORE@(u[:4,0]-Q_STAND[:4])/4
                    tau=np.mean(u[:4,4]/u[:4,3])
                    a={'fore':pos,'hip':pos*DT/(DT+tau),'hold':-pos*self.blend,'rest':0.,'zero':0.,'blend':pos*self.blend,'derivative':speed*DT}[law]
                    if law!='zero':u[:4,0]-=FORE*s*(ref+a)
                    if law=='zero':u[:4,0]+=s*(Q_STAND[:4]-u[:4,0])
                    u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
                else:
                    differential(u,s*6.*rate)
            return u
    c=Brake()
    return (lambda:c),(lambda t:Approach(t,c)if motion=='paired'else Plan(t))

def one(job):
    name,k=job
    d=common(k,*make(name))
    cols='mode mu r n m status active_s short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot clips cycle_rl_n cycle_rl_20n pre wheel quiet500 short_quiet'.split()
    return dict(config=name,issue=int(problem(d)),gap=k[4]if len(k)==6 else 1,**{s:d[s]for s in cols if s in d})
def list_near():
    return [k for k in dev() if k[1]>=.85]
if __name__=='__main__':
    seq=list_near()
    print('cases',len(seq),flush=True)
    tests=sys.argv[2:]or ['paired_'+law for law in 'weak more full early late fast slow light hip hold rest zero derivative'.split()]
    compare(ROOT/sys.argv[1],seq,tests,one,8)
