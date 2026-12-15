"""Reproduce the archived history trajectory and collect policy inputs, unchanged."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json,sys
import numpy as np
from s2r_coasting.brake_sim import DEV,CHECK,phase,read,sha,require
from s2r_contact.policy import prior
from . import phase_roll
from .phase_roll import store

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lookahead/last'
OLD=phase_roll.HERE/'正式'
PIN='d605e74d0a6f14dcb2f90c9e9e5b1c554e0e5875479108bab569ab3cb96c7470'


def run(job):
    out,key,args,initial=job
    original=phase.independent
    obj=[]
    def capture(*a,**kw):
        r=original(*a,**kw)
        obj.append(r)
        return r
    receipt=OLD/'回执.json'
    old=OLD/f'{key}_history.npz'
    require(sha(receipt)==PIN and sha(old)==json.loads(receipt.read_text())['sha'][old.name],'reference')
    with TemporaryDirectory(dir=HERE) as tmp:
        with patch.object(phase_roll,'HERE',HERE),patch.object(phase,'independent',capture):
            phase_roll.run((Path(tmp),key,args,initial,'history'))
        require(sha(Path(tmp)/old.name)==sha(old),'changed historical simulation')
    r,=obj
    index=np.flatnonzero(r.fire)
    with np.load(old) as z:
        np.testing.assert_array_equal(index,z['index'])
        u=z['mit']
        edges=z['switch']
    matrices=[]
    times=[]
    old_u=[]
    positions=[]
    steps=r.ticks[index]
    for e in edges:
        i=steps.searchsorted(e)
        k=index[i-5:i+1]
        require(np.all(r.walking[k[:-1]]) and not r.walking[k[-1]],'unexpected mode')
        x=np.array(r.actor.rows[i-5:i+1])
        previous=np.array([r.actor.driver.walk.previous_action(h) for h in u[k-1]])
        previous[-1]=0
        matrices.append(np.c_[x,previous,r.shaped[k]])
        times.append(r.ticks[k])
        old_u.append(prior.active(u[k]))
        positions.append(r.log[i-5:i+1])
    with (out/f'{key}.npz').open('xb') as f:
        np.savez_compressed(f,x=matrices,t=times,targets=old_u,clock=positions,history=sha(old))


def main(out):
    out.mkdir()
    for keys in (DEV,CHECK):
        jobs=[(out,k,a,phase_roll.initialize(k,raw,a)) for k,raw,a,_ in read(keys)]
        with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run,jobs))
        store(out/(keys[0][0]+'策略.json'),dict(files={k:sha(out/f'{k}.npz') for k in keys},
             model=prior.HASHES,nominal=[0,1,1450,0],source=PIN,
             c_prior=sha(out/'C策略.json') if keys==CHECK else None))


if __name__=='__main__':main(Path(sys.argv[1]))
