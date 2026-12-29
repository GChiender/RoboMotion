from probe_contact import run, Probe, Joined, DT, _smooth, MID, YAW_CAP, np
from core_v01.controller import REF, SIDE

class Mechanics(Probe):
    def _analytic(self,omega,gravity,q,dq,command,mode="walk"):
        if not self.label.startswith("mech"):
            return super()._analytic(omega,gravity,q,dq,command,mode)
        u=Joined._analytic(self,omega,gravity,q,dq,command,mode)
        if self.active and not self.rested and self.age>1:
            t=self.phase
            mode,style,damp,window=self.label.split("_")
            gate=_smooth((t-.275)/.145)*(1-_smooth((t-.42)/.08))
            if window=="swing":gate=_smooth((t-.05)/.225)*(1-_smooth((t-.42)/.08))
            if window=="reach":gate=_smooth((t-.275)/.145)*(1-_smooth((t-.42)/.13))
            gate*=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))
            i=2
            alpha=q[i]-REF[i]
            j=-.32*np.cos(alpha)*np.sin(q[i+4]+q[i+8])
            ab=-.32*(np.cos(q[i+4])+np.cos(q[i+4]+q[i+8]))*np.sin(alpha)-SIDE[i]*.21279*np.cos(alpha)
            if j<1e-6:return u
            tau = u[i+8,4]/u[i+8,3]
            dt=dict(imp=tau,pole=DT*tau/(DT+tau),half=DT/2,tick=DT)[damp]
            speed=dq[i+8]
            if style=="net":speed+=min(0.,ab*dq[i])/j
            if style=="ref":speed=(u[i+8,0]-q[i+8]-.002*dq[i+8])/tau
            if style=="opp":speed=min(speed,max(0.,-ab*dq[i])/j)
            if style=="pred":speed=(u[i+8,0]-q[i+8]-.002*dq[i+8])/tau+min(0.,ab*dq[i])/j
            u[i+8,0]-=gate*dt*max(0.,speed)
        return u

if __name__=='__main__':
    run(Mechanics,["hip_half_rl_late","knee_half_rl_late","knee_tick_rl_swing","knee_half_diag_late","mech_net_imp_late","mech_ref_half_late","mech_pred_half_late","mech_opp_tick_late","mech_net_imp_reach"])
