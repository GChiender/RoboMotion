"""Front hip friction and wheel resistance hypotheses only."""
import sys,copy,itertools,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import support as s,resist
from .support import require,write,sha

GRID=list(itertools.product((0.,1.,2.,3.,4.),(0.,.5,1.),(1.5,2.,2.5,3.)))
BASE=(0.,0.,1.5)


def front(bot,par,p):
    require(p in GRID,'limit')
    h,d,wheel=p
    v=copy.deepcopy(par)
    out=s.modify(bot,resist.WHEEL)
    m=out.model
    for leg in ('FL','FR'):
        k=leg+'_hip_joint'
        m.dof_frictionloss[m.joint(k).dofadr[0]]=h
        v[k]['extra_damping_nm_s_rad']=d
    for leg in ('FL','RL','FR','RR'):
        m.dof_frictionloss[m.joint(leg+'_foot_joint').dofadr[0]]=wheel
    np.testing.assert_array_equal(sorted(resist.force_rows(m)),np.flatnonzero(m.dof_frictionloss>0))
    return out,v


def one(args):
    src,n,p,out,tag=args
    row=s.replay(src,n,p,out,tag,alter=front)
    if out and p==BASE:
        with np.load(out/(n+'_'+tag+'.npz')) as z,np.load(out.parent/'被动阻力'/(n+'_full.npz')) as ref:
            for k in ref:np.testing.assert_array_equal(z[k],ref[k])
    return row


def run(src,out):
    ref=out.parent/'被动阻力/frozen.json'
    require(json.loads(ref.read_text())['full']==[0.,1.5,1.],'previous')
    out.mkdir()
    write(out/'plan.json',dict(grid=GRID,upstream=sha(ref),code=sha(Path(__file__)),
           columns=['front_hip_loss','extra_damping','wheel_loss'],train=s.TRAIN,check=s.TEST))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(one,[(src,n,p,None,'train') for p in GRID for n in s.TRAIN]))
        scores=[]
        for i,p in enumerate(GRID):
            r=train[i*2:i*2+2]
            score=s.rank(r)
            if score is None:continue
            stable=all((not y['passed'] or x['scores'][k]['passed']) for x,prior in zip(r,train[:2])
                    for k,y in prior['scores'].items())
            valid=stable and score[1]==0 and score[2]<=-12
            hip=float(np.mean([x['scores']['release']['leg_rad'][j] for x in r for j in (0,6)]))
            scores.append((score,hip,valid,p))
        best=min(scores)[-1]
        diag=min((x for x in scores if x[2]),key=lambda x:x[1])[-1]
        print('best front',best,diag,flush=True)
        write(out/'frozen.json',dict(train=train,ranking=scores,best=best,diag=diag))
        choices=[(BASE,'start'),(best,'best'),(diag,'front')]
        rows=list(pool.map(one,[(src,n,p,out,k) for n in s.TRAIN+s.TEST for p,k in choices]))
    for x in rows:
        if x['segment'] in s.TRAIN:require(dict(x,model='train') in train,'repeat')
    s.st.tables(out,rows)
    s.report(rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
