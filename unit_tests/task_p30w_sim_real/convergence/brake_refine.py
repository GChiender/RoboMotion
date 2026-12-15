"""SR13 matched pre-brake states, preserving solver and policy state across the split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

import closed_refine as cr
from closed_refine import (tc, s, sg, require, dyn, digest, trace_metrics, summarize,
                           table, write, LEVELS, HERE, ROOT, label)

DEST=ROOT/'同初态制动'
ARMS=('base','mid')


def after(grid,zero,h):
    require(h in LEVELS and grid[0]<zero<grid[-1] and np.all(np.diff(grid)>0),
            'invalid split clock')
    cut=grid[grid.searchsorted(zero)]
    require(cut<grid[-1], 'empty braking window')
    finer=np.arange(grid[0],grid[-1],h,dtype=np.int64)
    return cut,np.union1d(grid,finer[finer>cut])


def proof(sim,cut):
    ns=sim['t_ns']
    stop=ns.searchsorted(cut,'right')
    require(stop>0 and ns[stop-1]==cut,'no shared state at cut')
    # Acceleration and constraint forces are solver outputs for the following time step.
    # They can change at cut. Include all pre-step states through the cut itself.
    fields=('t_ns','q','dq','base_xyz','quat_xyzw','gyro','tau','effective_command_index')
    arrays=[sim[key][:stop] for key in fields if key in sim]
    if 'acc' in sim:
        arrays.append(sim['acc'][:stop-1])
    return digest(arrays)


def check_prefix(a,b,cut):
    for key,clock in [('sim_yaw','imu_ns'),('sim_q','state_ns'),('sim_wheel','state_ns'),
                      ('mit','tick_ns'),('forces','contact_ns')]:
        np.testing.assert_array_equal(a[clock],b[clock])
        mask=a[clock]<cut if key=='forces' else a[clock]<=cut
        np.testing.assert_array_equal(a[key][mask],b[key][mask])


def zero_angle(t,quat,zero,cut):
    from study import euler, quaternion_at
    stop=t.searchsorted(cut,'right')
    require(t[0]<=0<zero<=cut and stop>=2 and t[stop-1]==cut, 'uncovered zero or split')
    boundary=quaternion_at(t[:stop],quat[:stop],np.array([0,zero],np.int64))
    yaw=euler(boundary)[0]
    return float(yaw[1]-yaw[0])


def trial(job):
    n,arm,h,out=job
    require(arm in ARMS,'bad arm')
    c=tc.load_case(n)
    t0,end,a=c['t0'],c['end'],c['anchor']
    with np.load(cr.OUT/(label(n,arm,LEVELS[0])+'.npz'),allow_pickle=False) as file:
        base=dict(file)
    original=base['grid']+a
    np.testing.assert_array_equal(original,cr.clock(c,arm,LEVELS[0],end))
    cut,desired=after(original,c['bounds'][3],h)
    card,bot=tc.plant()
    first,second=(sg.Grid(t0,end,dyn.STEP_NS,desired) for _ in range(2))
    with patch.object(s,'np',first),patch.object(dyn,'np',second):
        raw,applied,sim,loads=s.roll(c,card,bot,arm,end)
    require(first.called==second.called==1,'solver clock not used')
    np.testing.assert_array_equal(desired,sim['t_ns'])
    np.testing.assert_array_equal(raw,applied)
    t=c['ticks'][c['warm']:c['warm']+len(raw)]-a
    metrics,v=tc.compare(c['meta'],a,c['real'],sim)
    b=trace_metrics(c,v)
    v.update(grid=desired-a,tick_ns=t,mit=raw,contact_ns=np.array([row[0] for row in loads])-a,
             forces=np.array([row[1:] for row in loads]),zero=c['bounds'][3]-a)
    check_prefix(base,v,cut-a)
    if h==LEVELS[0]:
        for key,val in v.items():
            np.testing.assert_array_equal(val,base[key])
    x=summarize(n,arm,metrics['summary'],b)
    precise=zero_angle(v['grid'],sim['quat_xyzw'],int(v['zero']),cut-a)
    # Retain both scores. A post-boundary IMU sample must never validate physical identity.
    x.update(solver_zero=precise, aligned_zero=b['sim']['zero_deg'],
             solver_brake_deg=x['sim_end']-precise,step_ns=h,cut_rel_ns=int(cut-a),offset_ns=int(cut-c['bounds'][3]),
             prefix_sha256=proof(sim,cut),grid_sha256=digest([v['grid']]))
    out_file=out/(label(n,arm,h)+'.npz')
    np.savez(out_file,**v)
    write(out_file.with_suffix('.json'),dict(metrics=metrics,braking=b,summary=x,sha256=tc.sha(out_file),
          independent=False,physical_transfer=False,source_sha256=c['meta']['native_sha256']))
    print(n,arm,h,x['offset_ns'],round(x['extra_return'],6),flush=True)
    return x


def manifest():
    require(cr.frozen()==tc.read(cr.OUT/'contract.json'),'prior contract drift')
    for filename,sha in tc.read(cr.OUT/'index.json')['files'].items():
        require(tc.sha(cr.OUT/filename)==sha,'previous results differ')
    return dict(prior=tc.sha(cr.OUT/'index.json'),arms=list(ARMS),levels=list(LEVELS),
                code=tc.sha(Path(__file__)),plan=tc.sha(HERE/'brake_plan.md'),
                physical_transfer=False,independent=False)


def main(out):
    prior=manifest()
    out.mkdir(exist_ok=False)
    write(out/'contract.json',prior)
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(trial,[(name,arm,h,out) for h in LEVELS for name in tc.CASES for arm in ARMS]))
    require(prior==manifest(),'result drift')
    for name in tc.CASES:
        for arm in ARMS:
            group=[r for r in data if r['case']==name and r['arm']==arm]
            require(len(group)==4 and len({r['prefix_sha256'] for r in group})==1 and
                    len({r['solver_zero'] for r in group})==1,'prebrake history changed')
    table(out/'制动响应.csv',data)
    write(out/'index.json',dict(files={f.name:tc.sha(f) for f in sorted(out.iterdir())},
                               physical_transfer=False,independent=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',nargs='?',type=Path,default=DEST)
    main(parser.parse_args().output)
