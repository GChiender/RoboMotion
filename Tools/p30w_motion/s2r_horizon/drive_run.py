"""Frozen six-way actuator timing contrasts. Only prefixes enter the simulator."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from s2r_mission import initial_run as old
from s2r_mission.initial_verify import strict
from . import drive
from .drive import MODES
c=old.c
SRC='50a8fc3d892ba28b6f1511a78ec6ee96e2e41b07a063a6cc5b45263f5df6b1d8'
WORK=c.ROOT/'unit_tests/task_p30w_s2r_horizon/drive'


def configure():
    c.s.au.WORK=c.s.e.SCRATCH=c.s.policy_clock.WORK=WORK


@contextmanager
def model(par,group):
    with old.model(par,group,[]):
        predictor=c.predict
        held=c.s.e.held

        def treatment(*args):
            mode=args[-2]
            delay=drive.delays(mode)[:,None]
            ticks=0
            def applied(d,new,prior,age):
                nonlocal ticks
                if ticks==0:
                    np.testing.assert_array_equal(d[:,0],drive.BASE)
                ticks+=1
                return held(delay,new,prior,age)
            base='history' if 'history' in mode else 'full'
            with patch.object(c.s.e,'held',applied):
                value=predictor(*args[:-2],base,args[-1])
            c.require(ticks==400,'substeps')
            return value

        with patch.object(c,'predict',treatment),patch.object(c,'NAMES',MODES):
            yield


def source(inputs,folder,record):
    fn=folder/record['file']
    c.require(c.sha(fn)==record['sha256'],'source hash')
    with np.load(fn)as f:ref=dict(f)
    raw,b=c.s.state.source(inputs,record['source'])
    order=[list(raw['joint_names']).index(k)for k in ref['axes']]
    c.require(order==b['order'].argsort().tolist(),'order')
    return ref,raw,b,order


def trial(job):
    inputs,folder,row,par,dest,task=job
    tag=row['segment']
    ref,raw,b,order=source(inputs,folder,row)
    resets=[c.s.Reset()for _ in MODES]
    seq=[]
    starts=ref['start']
    ids=range(len(starts)) if task!='verify' else reversed(range(len(starts)))
    fn=dest/(tag+'.npz')
    if task=='verify':
        with np.load(fn)as f:check=dict(f)
    if task=='smoke':ids=[0,1]
    with model(par,tag[0]):
        for j in ids:
            at=int(starts[j])
            cut=strict(raw,at)
            i=int(b['board'].searchsorted(at))
            c.require(b['board'][i]==at,'board time')
            z=c.closed(cut,at,int(b['edges'][0,0]),order,i,resets,ref['R'])
            z['normal']=z.pop('aux')[:,:40,:,0].mean(1)
            z['wheel20']=z.pop('frame')[:,:41,38:42]
            c.require((z['cutoff']<at).all(),'prefix')
            for k in ('start','cutoff'):
                np.testing.assert_array_equal(z[k],ref[k][j])
            for k in ('sim','mit','normal'):
                np.testing.assert_array_equal(z[k][[0,4]],ref[k][j,[1,3]])
            if task=='verify':
                for k,v in z.items():np.testing.assert_array_equal(v,check[k][j])
            else:seq.append(z)
    if task in ('verify','smoke'):
        print(task,tag,len(starts)if task=='verify' else 2,flush=True)
        return len(starts)*len(MODES)
    with fn.open('xb')as f:
        np.savez_compressed(f,**{k:np.stack([x[k]for x in seq])for k in seq[0]},
             truth=ref['truth'],gyro=ref['gyro'],axes=ref['axes'],models=MODES,R=ref['R'])
    print(tag,len(starts),flush=True)
    return dict(source=row['source'],segment=tag,n=len(starts),file=fn.name,sha256=c.sha(fn),prior=row['sha256'])


def locked(inputs,baseline,prior):
    c.require(c.sha(prior/'SHA256SUMS')==SRC,'reference version')
    for line in (prior/'SHA256SUMS').read_text().splitlines():
        h,k=line.split('  ',1)
        c.require(c.sha(prior/k)==h,'reference changes')
    old.validate(inputs,baseline,prior)
    files=[Path(__file__),Path(drive.__file__),Path(old.__file__),Path(c.__file__),
           Path(c.base.__file__),WORK/'plan.md',Path(sys.modules[strict.__module__].__file__)]
    return dict(sources={str(p.relative_to(c.ROOT)):c.sha(p)for p in files},reference=SRC,
                delays={k:drive.delays(k).tolist()for k in MODES},timestep_ms=0.5)


def run(inputs,baseline,prior,dest,task):
    config=locked(inputs,baseline,prior)
    par=c.load(baseline.parent/'坡度辨识01/冻结.json')['estimate']
    stage='开发' if task in ('train','smoke') else '复验'
    if task=='train':
        dest.mkdir()
        c.write(dest/'冻结.json',config)
    if task in ('review','verify'):
        c.require(config==c.load(dest/'冻结.json'),'protocol changed')
        c.require(c.sha(dest/'开发.csv')==c.load(dest/'开发锁定.json')['digest'],'changed development')
        for row in c.read(dest/'开发.csv'):
            c.require(c.sha(dest/row['file'])==row['sha256'],'development hash')
    jobs=[(inputs,prior/s,row,par,dest,task)
          for s in (['开发','复验'] if task=='verify' else [stage])
          for row in c.read(prior/s/'轨迹.csv')]
    if task=='smoke':
        configure()
        trial(jobs[0])
        return
    with c.ProcessPoolExecutor(max_workers=4,initializer=configure)as pool:
        rows=list(pool.map(trial,jobs))
    if task=='verify':
        c.require(sum(rows)==1980,'coverage')
        print('verified',sum(rows))
        return
    c.require(task in ('train','review')and sum(r['n']for r in rows)==(169 if stage=='开发'else 161),'coverage')
    c.require(locked(inputs,baseline,prior)==config,'changed')
    c.csv_out(dest/(stage+'.csv'),rows)
    c.write(dest/(stage+'锁定.json'),dict(digest=c.sha(dest/(stage+'.csv')),settings=c.sha(dest/'冻结.json')))


if __name__=='__main__':
    *files,task=sys.argv[1:]
    *inputs,baseline,prior,dest=map(Path,files)
    run(tuple(inputs),baseline,prior,dest,task)
