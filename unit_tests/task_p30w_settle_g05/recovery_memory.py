"""Paired in-simulator mechanism tests. Preserve the original request and all physical guards."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pressure import RawTurn,Transfer,DT,_smooth
from measure import ROOT,rows,tl
import pressure_grid as grid

class Recovery(RawTurn):
    drift_variant='full'
    def _balance(self,u,omega,gravity,q,dq,f,wz,theta,blend):
        if self.active and not self.ramped:
            if self.drift_variant=='full':
                pass
            elif self.age<=1:
                self.drift.fill(0)
            elif self.drift_variant=='yaw':
                self.drift[0]*=np.exp(-abs(wz)*DT)
            elif self.drift_variant=='hips':
                self.drift[0]=0.
            elif self.drift_variant=='wheels':
                self.drift[1]=0.
            elif self.drift_variant!='cycle':
                raise ValueError('unknown drift variant')
        Transfer._balance(self,u,omega,gravity,q,dq,f,wz,theta,blend)

def one(job):
    flavor,k=job
    current=grid.RawTurn
    try:
        grid.RawTurn=Recovery
        Recovery.drift_variant=flavor
        return {**grid.one((None,'memory',k)),'flavor':flavor}
    finally:
        grid.RawTurn=current

def base():
    main=[k for k in grid.inputs('seam') if k[0]=='step']
    hard=[]
    for f in ('early','high','nominal'):
        a=rows(ROOT/('verified/pressure/'+f+'.csv'))
        for x in ('peak_xy','error','cycle_rl_n','cycle_rl_20n','cycle_wz'):
            for r in sorted(a,key=lambda r:-abs(float(r[x])))[:3]:
                hard.append(('step',float(r['mu']),-1.3,int(r['n']),int(r['pause']),1,150))
    return main+list(dict.fromkeys(k for k in hard if k not in main))
def run(path,n,labels,fn=one):
    path.mkdir(exist_ok=False,parents=True)
    old=base()
    with ProcessPoolExecutor(n) as pool:
        for flavor in labels:
            d=list(pool.map(fn,[(flavor,k)for k in old]))
            tl.table(path/(flavor+'.csv'),sorted(d,key=lambda r:-len(r)))
            for name,v in [('matched',d[:135]),('stress',d[135:])]:
                a=[r for r in v if r['status']=='ok']
                print(flavor,name,len(a),len(v),set(r['status']for r in v if r['status']!='ok'),
                    *(np.round(z,5)for k in ('peak_xy','error','cycle_rl_n','cycle_rl_20n','cycle_all_n')for z in (np.mean([abs(r[k])for r in a]),max([abs(r[k])for r in a],default=0))),flush=True)
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]),sys.argv[3:])
