"""Reject transient torsion when the sign is changing or the spring is already unloaded."""
import sys
from collections import deque
import numpy as np
from closure import ROOT,common,compare,rows,problem
from angle_control import Spin,Approach
from core_v03.controller import MID,LOW,FORE,Q_STAND,DT

def allocate(config):
    rule,portion=config.split('_')
    class Sense(Spin):
        def reset(self):
            super().reset()
            self.poses=deque(maxlen=3)
        def step(self,omega,gravity,q,dq,command,mode='walk'):
            u=super().step(omega,gravity,q,dq,command,mode)
            x=self.hip_forecast
            p=FORE@(q[:4]-Q_STAND[:4])*.447/(4*.3015)
            goal=FORE@(u[:4,0]-Q_STAND[:4])*.447/(4*.3015)
            self.poses.append(x)
            def consistent(values):
                return np.sign(x)*max(0.,min(v*np.sign(x)for v in values))
            if rule=='current':val=x
            if rule=='sign':val=consistent([x,p])
            if rule=='history':val=consistent(self.poses)
            if rule=='median':val=np.median(self.poses)
            if rule=='two':val=consistent(list(self.poses)[-2:])
            if rule=='spring':val=consistent([x,p-goal])
            if rule=='relax':val=consistent([x,x+x-p])
            if rule=='confidence':val=x*abs(p)/(abs(p)+abs(p-x)+1e-10)
            if rule=='bound':val=np.sign(x)*min(abs(x),MID*DT)
            if rule=='slew':val=np.sign(x)*min(abs(x),2*MID*DT)
            self.hip_forecast=float(portion)*val
            return u
    c=Sense()
    return (lambda:c),(lambda target:Approach(target,c))

def keys():
    rr={}
    for pref in ['allocated','pilot_spin']:
        for f in sorted((ROOT/pref).glob('*.csv')):
            if 'same' in f.stem:continue
            for r in rows(f):
                if r['status']!='released' or max(abs(float(r[k])) for k in ('error','short_error'))>1.85 or any(int(r[k]) for k in ('pre','wheel','clips'))or max(float(r[k]) for k in ('cycle_psi_dot','cycle_wz'))>1.3:
                    rr[r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m'])]=1
    rr['waypoint',.9,-1.3,150,1,150]=1
    return list(rr)

def test_pair(job):
    config,k=job
    d=common(k,*allocate(config))
    cols='mode mu r n m status short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot clips cycle_rl_n cycle_rl_20n pre wheel quiet500 short_quiet'.split()
    return dict(config=config,issue=int(problem(d)),gap=k[4]if len(k)==6 else 1,**{s:d[s]for s in cols if s in d})
if __name__=='__main__':
    tests=sys.argv[2:]or [f'{s}_1'for s in ('sign','history','median','two','spring','relax','confidence','bound','slew')]+['current_0.5','current_0.75','two_0.75','history_0.75','median_0.5']
    seq=keys()
    print(len(seq),flush=True)
    compare(ROOT/sys.argv[1],seq,tests,test_pair,11)
