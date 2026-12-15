"""Free-body rollouts. This code can see only a start/end grid and recorded SE2 during integration."""
import json
from pathlib import Path
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from s2r_transfer import timed
from .policy import prior,sha,write,require,MS,calibrate
from .policy_clock import choose,BRIDGE,LIB,ROOT
from .policy_forecast import shape, Feed

VARIANTS={'m00':('yaw',False),'guard':('yaw',False),'sync':('sync',False),
          'hold':('sync','limited'),'unbounded':('sync','plain')}


def bare(raw):
    return {name:raw[name] for name in ('cmd','cmd_board_ns')}


def cycle(commands):
    walking=(commands**2).sum(1)>prior.CFG['cutoff_value']
    fired=np.ones(len(walking),bool)
    for k in range(1,len(walking)):
        fired[k]=(not fired[k-1]) or walking[k]!=walking[k-1]
    return walking,fired


class Instrument:
    def __init__(self,runner,hold):
        self.driver=runner.actor.driver
        self.feed=Feed(self.driver,hold)
        self.runner=runner
        self.rows=[]

    def step(self,w,down,q,dq,unused):
        r=self.runner
        i=len(r.targets)
        self.rows.append(np.r_[w,down,q,dq])
        return self.feed.action(r.walking[i],w,down,q,dq,r.shaped[i])


def free(raw,grid,lag,variant):
    require(set(raw)=={'cmd','cmd_board_ns'},'free simulation reads SE2 only')
    r=timed.Aligned(raw,grid,timed.SYNC)
    mode,hold=VARIANTS[variant]
    guard=0 if variant=='m00' else lag
    prefix=np.arange(-300,0)*10*MS+r.ticks[0]
    r.shaped=(shape(raw,r.ticks,guard,mode) if mode=='yaw' else
              shape(raw,np.r_[prefix,r.ticks],guard,mode)[300:])
    r.walking,fired=cycle(r.shaped)
    if variant=='m00':
        np.testing.assert_array_equal(fired,r.fire)
        np.testing.assert_array_equal(r.filtered,r.shaped[:,2])
    r.fire=fired
    r.filtered=r.shaped[:,2]
    r.actor=Instrument(r,hold)
    return r


def sim(job):
    path,src,dest,group,variant,lag=job
    raw=timed.load_raw(path)
    inputs=timed.group(raw,group-1)
    # trial() passes a scalar command that Aligned.step intentionally ignores.
    runner=free(bare(raw),inputs['board'],lag,variant)
    score,arr=timed.compare(runner,inputs,raw)
    if variant=='m00':
        with np.load(src/f'g{group}_4_10_-1.npz') as f:
            for field in f.files:
                np.testing.assert_array_equal(f[field],arr[field])
    arr.update(shaped=runner.shaped,walk=runner.walking,observation=runner.actor.rows)
    name=f'g{group}_{variant}.npz'
    with (dest/name).open('xb') as f:
        np.savez_compressed(f,**arr)
    score.update(group=group,variant=variant,source=name,sha256=sha(dest/name))
    print(group,variant,*(round(score[k],5) for k in
          ('yaw_rmse_deg','worst_leg_rmse','worst_wheel_rmse','comparison')),score['pass_count'],flush=True)
    return score


def freeze(rawpath,src,dest):
    raw=timed.load_raw(rawpath)
    c=prior.clip(raw,0)
    tests=calibrate(raw)
    ticks=c['steps'][1:][np.diff(c['u'])!=0]
    t=raw['cmd_board_ns']
    ages=(ticks-t[t.searchsorted(ticks)-1])/1000
    lag=choose(tests,ages)
    here=Path(__file__).resolve().parent
    code=[*sorted(here.glob('policy*.py')),BRIDGE,Path(timed.__file__),Path(prior.__file__),
          Path(timed.r.__file__),ROOT/'unit_tests/task_p30w_sim_real/interactive/policy_input.py',
          ROOT/'unit_tests/task_p30w_sim_real/policy/turn_driver.py']
    contract=dict(guard_us=lag,choices=tests,ages_us=ages.tolist(),variants=VARIANTS,
           criterion='first group only, maximize active hits then minimize wheel RMSE then maximize margin',
           inputs={p.name:sha(p) for p in [rawpath,LIB,*[src/f'g{i}_4_10_-1.npz' for i in (1,2)]]},
           models=prior.HASHES,source={str(p.relative_to(ROOT)):sha(p) for p in code},
           version={'ort':prior.ort.__version__,'numpy':np.__version__},
           scope='same session development. No independent test. Previous analysis has seen both groups.')
    dest.mkdir()
    write(dest/'freeze.json',contract)
    return lag


def run(rawpath,src,dest):
    lag=freeze(rawpath,src,dest)
    jobs=[(rawpath,src,dest,i,k,lag) for i in (1,2) for k in VARIANTS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores=list(pool.map(sim,jobs))
    write(dest/'physical.json',dict(freeze=sha(dest/'freeze.json'),scores=scores))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
