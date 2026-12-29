from probe_contact import run, Joined, DT, _smooth, MID, YAW_CAP, np

class Rolloff(Joined):
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and self.age>1:
            t=self.phase
            style,damp,window=self.label.split("_")
            end=dict(half=.225, quarter=.25, mirror=.45, early=.15)[window]
            gate=_smooth((t-.05)/.225)*(1-_smooth((t-.5)/end))
            gate*=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            tau = u[10,4]/u[10,3]
            dt=dict(imp=tau,pole=DT*tau/(DT+tau),half=DT/2,tick=DT)[damp]
            speed=max(0.,dq[10]) if style.startswith("hold") else dq[10]
            if style.endswith("pitch"):u[6,0]+=0.5*gate*dt*speed
            u[10,0]-=gate*dt*speed
        return u
if __name__=='__main__':
    run(Rolloff, ["hold_tick_half","hold_imp_half","hold_tick_mirror","hold_imp_mirror","hold_pole_early","hold_pole_half","hold_half_half","holdpitch_tick_half","bothpitch_tick_half","both_imp_half"])
