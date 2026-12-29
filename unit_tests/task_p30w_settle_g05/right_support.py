"""Counterfactuals for a late loss of planar stability on high-friction right turns."""
from right_restore import Restore,Reserved,inputs
from right_memory import Memory
from wheel_margin import plans
from measure import ROOT,tl,rows,straight
from pressure import H,ROOM,LIVE
from core_v03.controller import ROLL,DT,MID,TURNS,_smooth,Q_STAND,FORE,SIDE
from core_v03.odometry import rolling
from observe_lag import align
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np,sys
from bilateral import grid

class Suspension(Memory):
    axes=('roll',)
    memory_test='lateral'
    start='contact'
    def reset(self):
        super().reset()
        self.steering=False
        self.rear_motion=0
        self.prev=0.
        self.bounded=False
        self.attitude=np.zeros(2)
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        z=command[2]
        if not z and self.prev<-MID and mode=='walk':
            self.steering=True
        if z>0 or mode!='walk':self.steering=False
        entry=self.gap and z<-MID and self.previous_request<-MID and mode=='walk'
        options=self.start.split('+')
        if entry:
            high=abs(self.velocity[2])>=LIVE-1.e-8
            self.window='late' if ('late'in options or 'adapt'in options and high)else 'full'
            if 'fresh'in options and not high:self._clock_reset()
            if 'neutral'in options and not high:
                self._forget()
                self.integral=self.anchor=self.blend=0.
                self.scale=1.
            self.bounded=high
            self.rear_motion=1
        elif z>=-MID:self.rear_motion=0
        u=super().step(omega,gravity,q,dq,command,mode)
        self.prev=z
        tau=np.sqrt(H/9.81)
        if self.steering and not z and 'coast'in options:
            u[:4,0]+=.5*(-gravity[1]+tau*omega[0])*_smooth((abs(self.velocity[2])-MID)/(LIVE-MID))
            self._guard(u,q,dq)
        if self.rear_motion:
            age=self.rear_motion*DT*TURNS[-1][0]
            self.rear_motion+=1
            # Dampen the component that is visible at the body pitch horizon.
            if 'velocity'in options or 'pitch'in options or 'accel'in options or 'trim'in options:
                raw=gravity[0]+omega[1]*tau
                self.attitude[0]+=DT/(tau+DT)*(raw-self.attitude[0])
                delta=H/tau*self.attitude[0]
                if 'velocity'in options:delta=H*omega[1]
                if 'accel'in options:delta=H/tau*gravity[0]
                if 'trim'in options:delta=H/tau*raw
                gate=_smooth(age-1.) if 'later'in options else 1.
                x=u[12:,1]
                x+=np.clip(gate*ROLL*delta,min(0.,-ROOM-x.min()),max(0.,ROOM-x.max()))
            if 'leg'in options:
                # Rotate the nominal hip-to-wheel line to compensate trunk pitch.
                u[4:8,0]-=.5*(gravity[0]+tau*omega[1])
                self._guard(u,q,dq)
            if 'torsion'in options:
                u[:4,0]+=.5*(-gravity[1]+tau*omega[0])
                self._guard(u,q,dq)
        return u

def cases(name):
    if name=='trouble':
        bad={(int(r['n']),int(r['pause'])) for tag in ('adjacent_right','hip_restore') for r in rows(ROOT/tag/'nearby.csv')if r['status']!='ok'}
        return [k for k in plans('nearby')if (k[3],k[4])in bad]
    if name=='worst':
        return [k for k in plans('nearby')if (k[3],k[4])in [(184,7),(184,13),(185,5),(186,3),(186,8),(188,4)]]
    return inputs(name)
def assign(label):
    start,*actions=label.split(':')
    props={'start':start}
    if actions:props['memory_test']=actions[0]
    if len(actions)>1:props['axes']=tuple(actions[1].split(','))
    return type('Decision',(Suspension,),props)

def simulate(job):
    label,k=job
    c=assign(label)()
    item=dict(label=label,mu=k[1],r=k[2],n=k[3],pause=k[4],m=k[-1])
    try:
        v=straight(k,lambda:c)
        item.update(status='ok'if v['quiet500'] and not any(v[x]for x in ('ref_change','pre','wheel','clips'))else 'limits',**v)
    except (ValueError,KeyError,AssertionError)as e:item['status']=repr(e)
    item.update(trims=c.trims,tilt=c.tilt_peak)
    return item

def run(dest,workers,group,labels):
    if group=='trial':
        grid.RawTurn=assign(labels[0])
        grid.inputs=cases
        grid.run(dest,labels[1:],workers)
        return
    with ProcessPoolExecutor(workers)as p:
        data=list(p.map(simulate,product(labels,cases(group))))
    tl.table(dest,sorted(data,key=lambda r:-len(r)))
    for label in labels:
        a=[r for r in data if r['label']==label]
        b=[r for r in a if r['status']=='ok']
        print(label,len(b),'/',len(a),[(r['n'],r['pause'])for r in a if r['status']!='ok'][:6],*[round(max(abs(r[k]) for r in b),4)for k in ('tilt','trims','cycle_rl_n','error','peak_xy')]if b else [])
if __name__=='__main__':run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
