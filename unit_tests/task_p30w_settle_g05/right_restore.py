"""Check which pre-saturation support signal changes the four failed right turns."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys
from bounds_trace import intervention
from wheel_margin import Reserved,plans
from measure import ROOT,straight,tl,Contact
from sensed_return import Sensed
from suspension import balance
from core_v03.controller import ROLL,DT,MID,TURNS,_smooth
from pressure import H,ROOM
from bilateral import grid

class Restore(Reserved):
    axes=('roll',)
    window='full'
    def reset(self):
        super().reset()
        self.recovery=0
        self.tilt_peak=0.
        self.max_weight=0.
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if mode!='walk' or z>=-MID:self.recovery=0
        elif self.gap and self.previous_request < -MID:self.recovery=1
        u=super().step(omega,gravity,q,dq,command,mode)
        if self.recovery:
            age=self.recovery*DT*TURNS[-1][0]
            self.recovery+=1
            tau=np.sqrt(H/9.81)
            roll=-gravity[1]+tau*omega[0]
            pitch=gravity[0]+tau*omega[1]
            self.tilt_peak=max(self.tilt_peak,np.linalg.norm(gravity[:2]))
            if self.window=='late':gain=_smooth(age-1)
            elif self.window=='full':gain=1.
            elif self.window=='early':gain=1.-_smooth(age-1.)
            elif self.window=='tilt':
                gain=_smooth((np.linalg.norm(gravity[:2])-.03/H*DT)*H/(.03*tau))
            else:raise KeyError(self.window)
            self.max_weight=max(self.max_weight,gain)
            for axis in self.axes:
                if axis=='roll':
                    u[:4,0]+=.5*gain*roll
                elif axis=='pitch':
                    x=u[12:,1]
                    delta=ROLL*H/tau*pitch*gain
                    x+=np.clip(delta,min(0.,-ROOM-x.min()),max(0.,ROOM-x.max()))
                elif axis=='rate':u[:4,0]+=.5*gain*tau*omega[0]
                elif axis=='gravity':u[:4,0]+=.5*gain*(-gravity[1])
                else:balance(u,omega,gravity,q,dq,axis,gain)
            if gain:self._guard(u,q,dq)
        return u

def candidate(name):
    if name=='base':return Contact
    if name=='sensed':return Sensed
    if name=='reserved':return Reserved
    phase,axes=name.split(':')
    return type('Compare',(Restore,),dict(window=phase,axes=axes.split('+')))

def sample(job):
    label,k=job
    c=candidate(label)()
    result=dict(label=label,shape=k[0],mu=k[1],r=k[2],n=k[3],pause=k[4],m=k[-1])
    try:
        d=straight(k,lambda:c)
        flags=any(d[v]for v in ['clips','pre','wheel','ref_change']) or not d['quiet500']
        result.update(status='limits' if flags else 'ok',**d)
    except (KeyError,AssertionError,ValueError) as e:result['status']=repr(e)
    result.update(trims=getattr(c,'trims',0),tilt=getattr(c,'tilt_peak',None),gate=getattr(c,'max_weight',None))
    return result

def inputs(label):
    if label=='witness':return intervention()
    if label=='mixed':
        return intervention()+[('step',mu,-1.3,n,g,1,150)for mu,n,g in product((.5,.7,.9),(150,170),(2,5,8,14,40))]
    return plans(label)

def run(dest,workers,label,names):
    with ProcessPoolExecutor(workers)as pool:
        results=list(pool.map(sample,product(names,inputs(label))))
    tl.table(dest,sorted(results,key=lambda r:-len(r)))
    for n in names:
        a=[r for r in results if r['label']==n];b=[r for r in a if r['status']=='ok']
        print(n,len(b),'/',len(a),{r['status'] for r in a if r['status']!='ok'},*[round(max(abs(r[v])for r in b),4) for v in ('cycle_rl_n','cycle_rl_20n','error','peak_xy')]if b else [])
if __name__=='__main__':run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
