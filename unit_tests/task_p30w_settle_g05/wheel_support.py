"""Compare predicted roll/pitch damping on the loaded diagonal. Same raw commands."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np,sys
from firm_landing import Firm,LIVE
from core_v01.controller import REF,FORE,SIDE
from core_v03.controller import DT,TURNS,MID,_smooth
from share_probe import jac,taper,per_wheel
from settle import vertical_rate
from measure import ROOT,sim,tl
from raw_review import inspect
from review import check
from pressure import diagonal

class Suspension(Firm):
    config='all:rate:damped:restart'
    def _analytic(self,omega,gravity,q,dq,command,mode='walk'):
        u=super()._analytic(omega,gravity,q,dq,command,mode)
        support,basis,tau,onset=self.config.split(':')
        awake=self.motion_ticks and command[2]<0 and self.entry_rate>=LIVE-1e-8
        braking=mode=='walk' and not command[2] and self.velocity[2]<=-LIVE+1e-8
        if not awake and not (braking and onset=='approach'):return u
        gain=1.-_smooth(DT*self.motion_ticks*TURNS[-1][0]-1.)
        if gain<=0:return u
        if basis=='diagonal':
            diagonal(u,omega,q,-gain if tau=='period' else -.5*gain)
            return u
        indexes={'all':range(4),'pair':[1,2],'front':[1],'others':[0,1,3]}[support]
        for i in indexes:
            j,vz=vertical_rate(q,dq,omega,i)
            lever=j[0]+SIDE[i]*.067
            t,l=q[4+i],q[8+i]
            length=.3015*FORE[i]-.32*(np.sin(t)+np.sin(t+l))
            body=lever*omega[0]-length*omega[1]
            speed={'rate':body,'fall':min(0.,body),'contact':min(0.,vz),'motion':vz}[basis]
            p,d=u[i+8,3:5]
            dt=DT if tau=='period' else DT*d/(d+p*DT)
            dz=gain*dt*speed
            dd=dz/max(jac(i,q,gravity),.1)
            u[i+8,0]+=dd
            u[i+4,0]-=.5*dd
        return u

def model(label):
    return type('RollPitch',(Suspension,),dict(config=label))

def assess(job):
    name,k=job
    old=sim.Recorder
    memory={}
    class Review(old):
        def finish(self):
            d=super().finish()
            memory.update(d)
            return d
    try:
        sim.Recorder=Review
        r=inspect(k,model(name))
        if r['status']=='ok':
            r.update(per_wheel(memory['normal'],k[3]+k[4]))
            r['early_all_20n']=max(r['early_'+limb+'_20n']for limb in ('FL','FR','RL','RR'))
        return dict(config=name,**r)
    finally:sim.Recorder=old

def configs():
    return [':'.join(k)for k in product(['all','pair','front','others'],['rate','fall','contact','motion'],['damped','period'],['restart','approach'])]

def run(path,n):
    k=('step',.9,-1.3,150,2,1,150)
    with ProcessPoolExecutor(n)as ex:
        data=list(ex.map(assess,[(tag,k)for tag in configs()]))
    tl.table(path,sorted(data,key=lambda r:-len(r)))
    safe=[r for r in data if r['status']=='ok' and r['early_RL_n']<837.833 and r['early_RL_20n']<307.83 and r['early_RL_ns']<91.7 and r['cycle_rl_n']<1589 and r['cycle_rl_20n']<585 and r['cycle_all_n']<1589 and r['peak_xy']<.146 and abs(r['error'])<1.926]
    for r in sorted(safe,key=lambda r:r['early_all_20n'])[:10]:
        print(r['config'],*[round(r[k],3) for k in ['cycle_rl_n','cycle_rl_20n','error','peak_xy','early_RL_n','early_RL_20n','early_FR_20n','early_FL_20n','early_RR_20n']])
    print(len(safe),'passed',sum(r['early_all_20n']<342.81 for r in safe),'early all',flush=True)
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]))
