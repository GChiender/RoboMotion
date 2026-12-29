"""When the chassis is still rocking, protect pitch and shorten vertical travel near touchdown."""
import sys
from load_transfer import ApproachRest,ROOT,inspect,compare,analyze,DT,MID,hip_reference,project_calf,np,FORE,SIDE,Q_STAND,_smooth
from measure import rows
from stress_spin import balance
from core_v03.odometry import rolling

class Stance(ApproachRest):
    control='yaw+roll'
    support='guard'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.active and not self.ramped:
            code=self.support
            factor=1.-_smooth(self.age-1.)
            if code.startswith('all_'):factor=1.;code=code[4:]
            if code.startswith('first_'):factor=1.-_smooth(self.age);code=code[6:]
            if code in ('damper','tick','level','pitch','roll','half','lead','pd'):
                balance(u,omega,gravity,q,dq,code,factor)
            if code in ('recover','capture','opposite','impedance','flat','soft'):
                tau=np.sqrt(.447/9.81)
                roll=-gravity[1]
                if code=='impedance':tau=np.mean(u[:4,4]/u[:4,3])
                if code=='flat':tau=0.
                if code=='soft':tau=DT
                if code=='capture':roll=0.
                u[:4,0]+=factor*(roll+omega[0]*tau)*(-.5 if code=='opposite' else .5)
            if code in ('ground','lift','strike','tap','support','height'):
                k=u[8:12,0]-Q_STAND[8:12]
                c={'ground':.5,'lift':.25,'strike':.125,'tap':.0625,'support':.25,'height':.125}[code]
                dk=-factor*c*(k if code in ('support','height') else np.minimum(k,0.))
                u[8:12,0]+=dk;u[4:8,0]-=.5*dk
            if code in ('pitchspeed','pitchvel','sagittal','rate'):
                a=0 if code=='rate' else np.sqrt(9.81*.447)*gravity[0]
                if code!='pitchspeed':a+=.447*omega[1]
                u[12:,1]+=factor*a*12.345679012345679*(-1 if code=='sagittal'else 1)
            if code!='none':
                u[:4,0]=hip_reference(u[:4],q[:4],dq[:4])
                u[4:12,0]=project_calf(u[4:12],q[4:12],dq[4:12])
        return u

def tricky():
    taken=[(int(r['n']),int(r['pause']))for r in rows(ROOT/'leveling/phase.csv')if r['status']!='ok']
    return [('step',.9,-1.3,n,g,1,150)for n,g in taken]
def sample():
    a=tricky()
    return a[::3]+[('step',.9,-1.3,n,g,1,150)for n,g in ((163,45),(157,30),(163,13),(164,5),(161,10),(155,23),(151,27),(157,27))]
def probe(job):
    name,k=job;Stance.support=name
    return dict(label=name,**inspect(k,Stance))
def one(k):return inspect(k,Stance)
if __name__=='__main__':
    if sys.argv[2]=='wide':
        Stance.support=sys.argv[3]
        compare(ROOT/sys.argv[1],sys.argv[4:],8,one)
    else:
        names=sys.argv[3:] or 'guard recover capture impedance flat soft opposite strike tap lift ground height support tick damper level pitchspeed pitchvel sagittal rate'.split()
        analyze(ROOT/sys.argv[1],names,tricky() if sys.argv[2]=='all' else sample(),9,probe)
