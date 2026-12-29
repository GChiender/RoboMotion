"""Check projection periods implied by held commands and actuator time constants."""
from wheel_path import leg,study,Transfer,straight,np,DT,MID,LOW,YAW_CAP,_smooth,ROOT,sys

class Project(Transfer):
    variant='pair-be'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        if not(self.active and not self.rested and not self.ramped and self.age>1):
            return u
        taper=1-_smooth((self.brake_deficit-LOW)/(MID-LOW))
        t=self.phase
        g=_smooth((abs(self.velocity[2])-MID)/(YAW_CAP-MID))*taper
        w,period=self.variant.split('-')
        gate=_smooth((t-(.5 if w in ('end','touch') else .275))/.225)*(1-_smooth((t-.725)/.225))
        if gate*g==0:return u
        for i in ([2,1] if w in ('end','pair') else [2]):
            J,v=leg(q,dq,omega,i)
            j=np.s_[i:i+9:4]
            k,d=u[j,3:5].T
            a=J/k
            tau=d/k
            if period=='be':dt=DT*tau/(DT+tau)
            elif period=='tick':dt=DT
            elif period=='exp':dt=tau*(-np.expm1(-DT/tau))
            elif period=='stop':dt=tau*(1-np.exp(-DT*2/tau))
            else:dt=DT/2
            u[j,0]-=g*gate*dt*v*a/max(1e-8,J@a)
        return u

def one(job):
    label,key=job
    Project.variant=label
    try:return dict(name=label,**straight(key,Project))
    except Exception as e:
        print('error',job,repr(e))
        return None
if __name__=='__main__':
    names=[w+'-'+p for w in ('end','pair','touch','one') for p in ('half','be','exp','tick','stop')]
    keys=[('step',mu,-1.3,150,g,1,150)for mu in (.9,.7,.5)for g in (2,3)]
    study(ROOT/sys.argv[1],names,keys,one)
