from probe_contact import run, Joined, DT, _smooth, MID, YAW_CAP, np

class Recovery(Joined):
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and self.age>1:
            t=self.phase
            style,damp,window=self.label.split("_")
            end=dict(half=.225,mirror=.45,early=.15)[window]
            gate=_smooth((t-.05)/.225)*(1-_smooth((t-.5)/end))
            gate*=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            if not self.ramped:
                a=self.brake_deficit/YAW_CAP
                gate*=dict(linear=a, squared=a*a, smooth=_smooth(a), brake=_smooth((a-.5)/.5), head=_smooth((a-MID/YAW_CAP)/(1-MID/YAW_CAP)), late=_smooth((a-0.25)/0.50))[style]
            tau = u[10,4]/u[10,3]
            dt=dict(imp=tau,pole=DT*tau/(DT+tau),half=DT/2,tick=DT)[damp]
            u[10,0]-=gate*dt*max(0.,dq[10])
        return u

if __name__=='__main__':
    from trials import cases
    run(Recovery,[v+"_"+r for v in ["squared","head","smooth","linear","brake"] for r in ["tick_half","pole_half"]], [k for k in cases("failure") if k[0]=="step"])
