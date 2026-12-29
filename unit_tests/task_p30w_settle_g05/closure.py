"""Pre-release feedback from the hip mode. Do not add any commands in stance."""
from itertools import product
from time_band import ROOT,trial,Plan,problem,rows
from same_plan import execute as same_run
from terminal_hip import extend,compare
from fused import Combined
from settle import ROOM
from core_v03.controller import DT,Q_STAND,_smooth,MID,LOW,TRACK,ROLL,SIDE,FORE
import numpy as np,sys

class Modal(Combined):
    formula='time'
    adaptation='normal'
    def step(self,omega,gravity,q,dq,command,mode='walk'):
        u=super().step(omega,gravity,q,dq,command,mode)
        if not (mode=='walk' and command[2] and self.braking and self.adaptation!='normal'):return u
        share=1.-_smooth((abs(self.velocity[2])-LOW)/(MID-LOW))
        if self.adaptation in ('full','power','modal'):
            share=1.-_smooth((abs(self.velocity[2])-MID)/(self.ceiling-MID))
        if not share:return u
        hip=FORE@(q[:4]-Q_STAND[:4])/4
        predicted=.447/.3015*hip
        if self.adaptation in ('forward','modal'):
            predicted+=.447/.3015*DT*FORE@dq[:4]/4
        rate=predicted/Plan.horizon
        strength=3. if self.adaptation in ('strong','power')else 1.
        d=SIDE*TRACK*ROLL*share*strength*rate
        w=u[12:,1]
        w+=np.sign(d)*np.minimum(abs(d),max(0.,np.min(ROOM-np.sign(d)*w)))
        return u
class Arrival(Plan):
    extra=0
    def next(self,omega,gravity,*,cancel=False):
        self.horizon=Plan.horizon+self.extra*DT
        return super().next(omega,gravity,cancel=cancel)

def collect():
    keys=extend()
    for f in ['track/sweep.csv','track/extra.csv','allocated/extra.csv','allocated/sweep.csv','allocated/phase.csv','allocated/waypoints.csv','allocated/check.csv']:
        if not (ROOT/f).exists():continue
        for r in rows(ROOT/f):
            if r['status']!='released' or max(abs(float(r[k]))for k in ('short_error','error'))>2 or max(float(r[k])for k in ('cycle_wz','cycle_psi_dot'))>1.3 or any(int(r[k])for k in ('pre','wheel','clips')):
                keys.append((r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m'])))
    keys+= [('waypoint',.9,-1.3,150,1,150)]
    return list(dict.fromkeys(keys))

def common(k,cls,plan):
    if k[0] in ('angle','both'):
        return trial(k,cls,plan)
    try:
        r=same_run(k,cls,plan)
        r['tail_deg']=r['post']
        return {**dict(zip(('mode','mu','r','n','gap','m'),k)),**r}
    except (ValueError,AssertionError,KeyError)as e:
        return {**dict(zip(('mode','mu','r','n','gap','m'),k)), 'status':repr(e)}

def call(args):
    cfg,k=args
    Modal.adaptation,x=cfg.split('_');Arrival.extra=float(x)
    d=common(k,Modal,Arrival)
    if len(k)==6:
        d={s:d[s]for s in ('mode','mu','r','n','m','status','short_error','error','tail_deg','drift_after_1500_deg','cycle_wz','cycle_psi_dot','clips','cycle_rl_n','cycle_rl_20n','pre','wheel','quiet500','short_quiet')if s in d}
    return dict(config=cfg,issue=int(problem(d)),**d)
if __name__=='__main__':
    labels=sys.argv[2:]or [f'{mode}_0'for mode in ['normal','slow','full','power','modal','strong','forward']]+[f'normal_{s}' for s in (1,2,3,4,6)]
    compare(ROOT/sys.argv[1],collect(),labels,call,11)
