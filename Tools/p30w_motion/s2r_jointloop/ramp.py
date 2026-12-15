"""Short simulation-only intervention after detecting single-step effort saturation."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from s2r_traction import hold_plant
from s2r_contact.catalog import read,load,csv_out,write,require,sha
from . import mission as m,condition as c,audit


class Ramp(hold_plant.Hold):
    def __init__(self,kd):
        super().__init__(kd)
        self.moving=False

    def apply(self,command,target):
        result=super().apply(command,target)
        active=max(abs(float(u)) for u in command)>1.e-10
        if self.moving and not active:
            result[-4:,4]=8
        self.moving=active
        return result


def match(old,new):
    with np.load(old/'trace.npz') as a, np.load(new/'trace.npz') as b:
        out=b['mit']
        n=min(len(out),len(a['mit']))
        other=a['mit'][:n]
        i=int(np.flatnonzero((out[:n]!=other).any(axis=(1,2)))[0])
        require(np.array_equal(a['plant'][:i],b['plant'][:i]) and
                np.array_equal(a['command'][:i+1],b['command'][:i+1]),'prefix')
        diff=out[i]-other[i]
        require(np.count_nonzero(diff)==4 and np.all(diff[-4:,4]==-4),'intervention')
        return i*20


def simulate(job):
    root,src,target,scene,r=job
    out=target/r['group']
    sid,model,mode=r['scene'],r['model'],r['mode']
    with patch.object(hold_plant,'Hold',Ramp):
        if mode in ('D','V'):
            meta=c.dynamic((out,scene,model,mode,src if mode=='D' else src.parent/'交付闭环01'))
        else:
            meta=m.trial((out,scene,r['terrain'],model,mode,10000))
    key=r['name']
    require(key==meta['name'],'run id')
    onset=match(root/r['group']/key,out/key)
    result,restarts,tests=audit.score((target,r['group'],meta))
    require(int(r['start_ms'])==result['start_ms']<=onset,'pre-effect')
    return dict(group=r['group'],name=key,first_change_ms=onset,**{k:r[k] for k in (
         'scene','mode','terrain','model','start_ms')},**{
             before+k:s[k] for before,s in [('baseline_',r),('trial_',result)]
             for k in ['peak_nm','brake_nm','over60_steps','stop_ms','excursion_mm','restarts','bad_resume','reason']},
             first_zero_ms=result['first_zero_ms'],trace_sha=meta['npz'],review_sha=meta['decision'],
             input_sha=meta.get('extra'),trial_issue=result['issue'],hit=result['collision'])


def run(root,cam,target):
    cases=read(root/'复核'/'逐次.csv')
    layouts={s['id']:s for s in m.scenes()+m.extra()+m.unseen()+m.layouts()}
    jobs=[(root,cam,target,layouts[r['scene']],r) for r in cases if r['mode'] in ('clean','pulse') or
           (r['group'] in ('D','V') and r['scene']=='P46' and r['model']=='fit1')]
    require(len(jobs)==114,'scope')
    target.mkdir()
    for g in {v[-1]['group'] for v in jobs}:(target/g).mkdir(parents=True)
    write(target/'design.json',dict(sha=sha(Path(__file__)),source=sha(root/'复核'/'逐次.csv'),
          paired=[(v[-1]['group'],v[-1]['name']) for v in jobs]))
    with ProcessPoolExecutor(max_workers=9) as pool:
        results=list(pool.map(simulate,jobs))
    csv_out(target/'对照.csv',results)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
