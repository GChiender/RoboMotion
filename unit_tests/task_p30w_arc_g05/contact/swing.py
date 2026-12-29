from probe_contact import run, Probe, Joined, DT, _smooth, MID, YAW_CAP, np
from core_v01.controller import REF, SIDE, Q_STAND

class Swing(Probe):
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        u=Joined._analytic(self,omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and self.age>1:
            t=self.phase
            style,damp,window=self.label.split("_")
            gate=_smooth((t-.05)/.225)*(1-_smooth((t-.42)/.08))
            if window=="flat":gate=_smooth((t-.05)/.225)*(1-_smooth((t-.275)/.225))
            if window=="touch":gate=_smooth((t-.05)/.225)*(1-_smooth((t-.5)/.15))
            gate*=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            i=2
            tau = u[i+8,4]/u[i+8,3]
            dt=dict(imp=tau,pole=DT*tau/(DT+tau),half=DT/2,tick=DT)[damp]
            speed=dq[i+8]
            if style=="extend":speed=-max(0.,speed)
            if style=="lift":speed=min(0.,speed)
            if style=="hold":speed=max(0.,speed)
            if style=="invert":speed*=-1
            if style=="thigh":speed=dq[i+4]
            if style=="roll":speed=dq[i]
            if style=="damp":speed=max(0.,speed)
            if style=="pitch":u[i+4,0]+=0.5*gate*dt*speed
            if style=="damp":u[i+4,0]+=0.5*gate*dt*speed
            u[i+8,0]-=gate*dt*speed
        return u

if __name__=='__main__':
    run(Swing,["extend_half_swing","lift_imp_swing","lift_tick_flat","both_tick_swing","invert_half_swing","thigh_tick_swing","roll_half_swing","pitch_tick_swing","damp_tick_swing","hold_tick_touch","hold_imp_flat","hold_imp_touch"])
