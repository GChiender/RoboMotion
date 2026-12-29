"""Does allocating additional brake time reduce the phase-dependent yaw impulse?"""
import sys
from confidence import ROOT,rows,compare,common,problem
from consensus import Consensus
from angle_control import Approach,Spin
from settle import Plan
from core_v03.controller import DT,LOW,MID
from reverse import brake_arc

def candidate(name):
    rule,ticks,terminal=name.split('_')
    ctrl=Consensus()if rule=='both' else Spin()
    class Finish(Approach if rule=='both'else Plan):pass
    Finish.horizon=int(ticks)*DT
    Finish.terminal={'low':LOW,'half':LOW/2,'tick':.1}[terminal]
    Finish.residual=brake_arc(Finish.terminal)
    return (lambda:ctrl),(lambda target:Finish(target,ctrl)if rule=='both'else Finish(target))

def dev():
    keys={}
    for label in ('allocated','pilot_spin','agreement'):
        for file in sorted((ROOT/label).glob('*.csv')):
            for r in rows(file):
                if r['status']!='released' or max(abs(float(r[k])) for k in ('error','short_error'))>1.9 or any(int(r[k]) for k in ('pre','wheel','clips'))or max(float(r[k]) for k in ('cycle_psi_dot','cycle_wz'))>1.3:
                    if r.get('style'):k=(r['style'],float(r['mu']),float(r['r']),int(r['n']),int(r['g']),int(r['m']))
                    else:k=(r['mode'],float(r['mu']),float(r['r']),int(r['n']),int(r['m']))
                    keys[k]=1
    for k in [('angle',.9,1.3,150,175),('angle',.9,1.3,167,233),('both',.9,-1.3,150,50),('both',.5,-1.3,161,50),('waypoint',.9,-1.3,150,1,150)]:keys[k]=1
    return list(keys)
def one(job):
    name,k=job
    d=common(k,*candidate(name))
    cols='mode mu r n m status active_s short_error error tail_deg drift_after_1500_deg cycle_wz cycle_psi_dot clips cycle_rl_n cycle_rl_20n pre wheel quiet500 short_quiet'.split()
    return dict(config=name,issue=int(problem(d)),gap=k[4]if len(k)==6 else 1,**{s:d[s]for s in cols if s in d})
if __name__=='__main__':
    seq=dev()
    print('dev',len(seq),flush=True)
    tests=sys.argv[2:]or [f'{m}_{s}_low'for m in ('none','both')for s in (8,10,12,16)]+[f'none_{s}_{x}'for s in (8,12,16)for x in ('half','tick')]
    compare(ROOT/sys.argv[1],seq,tests,one,8)
