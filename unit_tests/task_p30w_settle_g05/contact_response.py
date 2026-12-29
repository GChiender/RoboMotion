"""Analyse feedback around the rotational stance. All alternatives preserve requested and accepted yaw."""
import numpy as np,sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from right_support import Suspension,plans,cases,ROOT,tl,rows,straight
from core_v03.controller import ROLL,DT,MID,TURNS,_smooth,FORE,SIDE
from core_v03.odometry import rolling
from observe_lag import align
from pressure import H,ROOM,LIVE
from suspension import balance
from bilateral import grid

def affected():
    bad=set()
    for p in ('hip_restore/nearby','adjacent_right/nearby','hip_restore/distinct','hip_restore/unused'):
        for r in rows(ROOT/(p+'.csv')):
            if r['status']!='ok':
                bad.add((r['shape'],float(r['mu']),float(r['r']),int(r['n']),int(r['pause']),1,int(r['m'])))
    return sorted(bad)

def tasks(name):
    if name=='affected':return affected()
    if name=='history':return [*affected(),*plans('overview')]
    return cases(name)

class Support(Suspension):
    actions=('pitch',)
    axes=()
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if not self.rear_motion:return u
        elapsed=(self.rear_motion-1)*DT*TURNS[-1][0]
        tau=np.sqrt(H/9.81)
        roll=-gravity[1]+tau*omega[0]
        pitch=gravity[0]+tau*omega[1]
        x=u[12:,1]
        gain=1.
        if 'later' in self.actions and self.bounded:gain=_smooth(elapsed-1.)
        for axis in self.actions:
            delta=0.
            if axis=='later':continue
            if axis=='r':u[:4,0]+=.5*gain*roll
            elif axis=='v':u[:4,0]+=.5*gain*tau*omega[0]
            elif axis=='h':u[:4,0]-=.5*gain*gravity[1]
            elif axis=='rstep':u[:4,0]+=gain*DT/(DT+tau)*roll
            elif axis=='sag':u[4:8,0]+=.5*gain*pitch
            elif axis=='catch':delta=H/tau*pitch
            elif axis=='uncouple':
                # Components of the projected lean rate orthogonal to gravity.
                delta=H*omega[2]*gravity[1]
                u[:4,0]+=.5*gain*tau*omega[2]*gravity[0]
            elif axis=='time':
                _,g,p,d=align(omega,gravity,q,dq,'joint_time')
                delta=rolling(omega,gravity,q,dq)[0]-rolling(omega,g,p,d)[0]
            elif axis=='slip':
                delta=-rolling(*align(omega,gravity,q,dq,'joint_time'))[0]
            elif axis=='free':
                delta=rolling(*align(omega,gravity,q,dq,'joint_time'))[0]
            elif axis=='geometry':
                u[:4,0]+=.5*gain*roll
                # Rotate lower links opposite to measured trunk twist.
                u[4:8,0]-=gain*DT/(DT+tau)*pitch
            else:balance(u,omega,gravity,q,dq,axis,gain)
            if delta:x+=np.clip(gain*ROLL*delta,min(0.,-ROOM-x.min()),max(0.,ROOM-x.max()))
        if gain:self._guard(u,q,dq)
        return u

def candidate(label):
    mem,*args=label.split(':')
    return type('Trial',(Support,),dict(actions=args[-1].split('+'),memory_test=mem,start=args[0]if len(args)==2 else 'contact'))

def simulate(job):
    label,k=job
    c=candidate(label)()
    item=dict(label=label,mu=k[1],r=k[2],n=k[3],pause=k[4],m=k[-1])
    try:
        v=straight(k,lambda:c)
        item.update(status='ok'if v['quiet500'] and not any(v[x]for x in ('ref_change','pre','wheel','clips'))else 'limits',**v)
    except (ValueError,KeyError,AssertionError)as e:item['status']=repr(e)
    item.update(trims=c.trims,tilt=c.tilt_peak)
    return item
def study(dest,workers,group,labels):
    if group=='trial':
        grid.RawTurn=candidate(labels[0])
        grid.inputs=tasks
        grid.run(dest,labels[1:],workers)
        return
    with ProcessPoolExecutor(workers)as p:
        data=list(p.map(simulate,product(labels,tasks(group))))
    tl.table(dest,sorted(data,key=lambda r:-len(r)))
    for label in labels:
        a=[r for r in data if r['label']==label]
        b=[r for r in a if r['status']=='ok']
        print(label,len(b),'/',len(a),[(r['n'],r['pause'])for r in a if r['status']!='ok'][:6],*[round(max(abs(r[k])for r in b),4)for k in ('tilt','trims','cycle_rl_n','error','peak_xy')]if b else [])
if __name__=='__main__':study(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
