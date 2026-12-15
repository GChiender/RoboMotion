"""SR12. Compare timing variants on exactly one common integration grid per record."""
from pathlib import Path
import argparse
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np

import servo_probe as s
from servo_run import (inputs, write, summarize, digest, table, trace_metrics,
                       require, tc, dyn, MS, HERE, ROOT)

TAGS=('base','mid','lag','half','half_mid','half_lag')
NATIVE=ROOT/'驱动与接触'
UNIFIED=ROOT/'公共时钟'


class Grid:
    """Worker-local array adapter. Only add solver boundaries, never extra commands."""
    def __init__(self,start,stop,step,extras):
        self.target=(start,stop,step)
        self.extras=extras[(extras>start)&(extras<stop)]
        self.called=0

    def __getattr__(self,key):
        return getattr(np,key)

    def arange(self,*args,**kwargs):
        x=np.arange(*args,**kwargs)
        if args==self.target and x.dtype==np.int64:
            self.called+=1
            require(self.called==1,'unexpected duplicate clock construction')
            x=np.union1d(x,self.extras)
        return x


def arrivals(times,delay):
    require(delay.shape==(16,) and np.all(delay>=0) and np.all(np.diff(times)>0),'invalid queue')
    return times[:,None]+delay[None,:]


def simulate(c,tag,end):
    require(tag in TAGS,'not a paired delay arm')
    r=s.recipe(tag)
    card,bot=tc.plant()
    t0=c['t0']
    a=c['anchor']
    ticks=c['ticks'][c['warm']:c['ticks'].searchsorted(end,'right')]
    motion=ticks[(ticks>=c['switch'])&(ticks<=c['stand'])]
    extra=np.r_[motion+4500000,motion+6000000]
    first,second=(Grid(t0,end,dyn.STEP_NS,extra) for _ in range(2))
    with patch.object(s,'np',first),patch.object(dyn,'np',second):
        raw,applied,sim,_=s.roll(c,card,bot,tag,end)
    require(first.called==second.called==1,'clock insertion failed')
    before,prefix=s.history(c,r['lag_ms'])
    pre=np.stack([s.effective(u,r,t,c['stand']) for t,u in zip(before,prefix)])
    model_mit=np.concatenate((pre,applied[:,np.argsort(c['order'])]))
    stamps=np.r_[before,ticks]-a
    delay=np.tile([4*MS,0,0,round(r['lag_ms']*MS)],4)
    on=arrivals(stamps,delay)
    grid=sim['t_ns']-a
    indices=np.stack([col.searchsorted(grid,'right')-1 for col in on.T],axis=1)
    np.testing.assert_array_equal(indices,sim['effective_command_index'])
    require(indices.min()>=0,'history uncovered')
    active=model_mit[indices,np.arange(16)]
    q,dq,ff,kp,kd,cap=active.transpose(2,0,1)
    limits=np.minimum(cap,bot.limits)
    torque=np.clip(ff+kp*(q-sim['q'])+kd*(dq-sim['dq']),-limits,limits)
    np.testing.assert_allclose(torque,sim['tau'],rtol=0,atol=1.e-10)
    return dict(cmd=raw,cmd_order=c['order'],t=grid,stamps=stamps,model_mit=model_mit,
                on=on,source=indices.astype(np.int32),zero=c['bounds'][3]-a),sim


def job(args):
    name,tag,out=args
    c=tc.load_case(name)
    raw,sim=simulate(c,tag,c['end'])
    metrics,v=tc.compare(c['meta'],c['anchor'],c['real'],sim)
    b=trace_metrics(c,v)
    summary=summarize(name,tag,metrics['summary'],b)
    summary['clock_sha256']=digest([raw['t']])
    summary['solver_steps']=len(raw['t'])-1
    filename=out/f'{name}-{tag}.npz'
    np.savez(filename,**v,**raw)
    write(filename.with_suffix('.json'),dict(metrics=metrics,braking=b,summary=summary,
          independent=False,physical_transfer=False,sha256=tc.sha(filename),
          source_sha256=c['meta']['native_sha256'],anchor_ns=int(c['anchor'])))
    print(name,tag,summary['solver_steps'],round(summary['end_error'],3),flush=True)
    return summary


def manifest():
    require(tc.read(NATIVE/'contract.json')=={**inputs(),'wheel_names':list(s.WHEELS)},
            'SR12 inputs changed')
    return dict(native_sha256=tc.sha(NATIVE/'index.json'),arms=list(TAGS),
                source_sha256=tc.sha(Path(__file__)),plan_sha256=tc.sha(HERE/'grid_plan.md'),
                physical_transfer=False,independent=False)


def main(out):
    fixed=manifest()
    out.mkdir(exist_ok=False)
    write(out/'contract.json',fixed)
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(job,[(name,tag,out) for name in tc.CASES for tag in TAGS]))
    require(fixed==manifest(),'drift')
    for name in tc.CASES:
        require(len({r['clock_sha256'] for r in rows if r['case']==name})==1,'grid differs')
    table(out/'相同时钟误差.csv',rows)
    write(out/'index.json',dict(files={p.name:tc.sha(p) for p in sorted(out.iterdir())},
                               physical_transfer=False,independent=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',nargs='?',type=Path,default=UNIFIED)
    main(parser.parse_args().output)
