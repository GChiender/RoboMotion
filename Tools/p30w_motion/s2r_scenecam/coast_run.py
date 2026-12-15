"""Isolate each MuJoCo rollout. Only the calibration stage can scan C branches."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import json
import sys
import numpy as np

from s2r_jointpatrol import turn_sim as sim
from s2r_jointpatrol.turn_sim import free,require
from s2r_contact.policy_closed import Instrument
from . import coast_rule as rule

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_scenecam/coast'
OLD=sim.HERE
PIN='08eb4962e00fb6b0858c9e4153a62e39895962585b7ce4665370e65d9f600598'
C_ARMS=('base','online',*rule.CANDIDATES)
D_REF=('base','online','first1','first2','first3','delay5')
EXTRA=('xy_first','z_first','tape_first')


def pinned():
    manifest=OLD/'SHA256SUMS'
    require(free.sha(manifest)==PIN,'prior manifest')
    for line in manifest.read_text().splitlines():
        digest,name=line.split('  ',1)
        require(free.sha(ROOT/name)==digest,'source '+name)
    return {p.name:free.sha(p) for p in (HERE/'plan.md',Path(__file__),Path(rule.__file__))}


def save(path,doc):
    with path.open('x',encoding='utf-8') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False,
                  default=lambda x:x.item())
        f.write('\n')


def initial(key,raw,args):
    with patch.object(sim.prior.past,'HERE',HERE):
        return sim.prior.inputs('D1' if key=='D12' else key,raw,args)


def arms(candidate):
    if candidate not in rule.CANDIDATES:raise ValueError('no locked candidate')
    return D_REF+(candidate,*(candidate+'_first'+str(j) for j in (1,2,3)),candidate+'_delay5')+EXTRA


def setting(arm):
    if arm in D_REF:return arm,None
    if arm in EXTRA:return 'first1',None if arm=='tape_first' else arm
    name,_,timing=arm.partition('_')
    if name not in rule.CANDIDATES or timing not in ('','delay5','first1','first2','first3'):
        raise ValueError('branch')
    return timing or 'online',name


def integrate(args,start,arm,stamps,gyro,tape=None):
    timing,candidate=setting(arm)
    require((tape is not None)==(arm=='tape_first'),'tape isolation')
    apply=sim.apply
    def correct(q,omega):
        return apply(q,rule.update(candidate,q[3:6].copy(),omega))
    def scripted(actor,*unused):
        return tape[len(actor.runner.targets)].copy()
    with ExitStack() as stack:
        stack.enter_context(patch.object(sim,'HERE',HERE))
        if candidate:stack.enter_context(patch.object(sim,'apply',correct))
        if tape is not None:stack.enter_context(patch.object(Instrument,'step',scripted))
        return sim.integrate(args,start,timing,stamps,gyro)


def run(job):
    path,key,arm=job
    _,raw,args,labels=sim.archive(key)
    start=initial(key,raw,args)
    ref=free.original(key,'full')
    tape=ref['mit'] if arm=='tape_first' else None
    z=integrate(args,start,arm,raw['raw_imu_send_ns'],raw['raw_imu'][:,3:6],tape)
    for col,name in [('tick','tick'),('sensor','log'),('shaped','shaped'),('walk','walk')]:
        np.testing.assert_array_equal(z[col],ref[name])
    np.testing.assert_array_equal(z['events'][:,1],ref['switch'])
    if arm in ('base','tape_first'):np.testing.assert_array_equal(z['mit'],ref['mit'])
    if arm=='base':np.testing.assert_array_equal(z['history'][::40],ref['x'])
    require(len(z['events'])==len(labels),'switch count')
    with (path/(key+'_'+arm+'.npz')).open('xb') as f:np.savez(f,**z)
    print(key,arm,sim.fingerprint(z['history'])[:14],flush=True)


def launch(path,stage,lock=None):
    pins=pinned()
    if stage=='C':
        require(lock is None,'split')
        path.mkdir()
        jobs=[(path,key,a) for a in C_ARMS for key in free.DEV]
        save(path/'plan.json',pins)
    elif stage=='D':
        from .coast_select import validate
        candidate=validate(path,lock)
        jobs=[(path,'D12',a) for a in arms(candidate)]
    else:raise ValueError('stage')
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,jobs))
    require(pins==pinned(),'parameters changed')


if __name__=='__main__':
    launch(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]) if len(sys.argv)>3 else None)
