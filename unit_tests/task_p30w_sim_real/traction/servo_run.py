"""Run all 48 predeclared variants and verify SR11 reproduction and pre-stop identity."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import numpy as np

from servo_probe import (HERE, ROOT, BASE, ARMS, WHEELS, MJ, MS, tc, require, recipe,
                         roll, history, dyn)
from turn_summary import trace_metrics, contract, write


def inputs():
    ix=tc.read(BASE/'index.json')
    require(not ix['independent'] and not ix['physical_transfer'] and
            tc.read(BASE/'contract.json')==contract(),'invalid prior contract')
    for filename,digest in ix['files'].items():
        require(tc.sha(BASE/filename)==digest,'changed SR11 file')
    return dict(prior_sha256=tc.sha(BASE/'index.json'),cases=tc.CASES,arms=list(map(recipe,ARMS)),
                source={f:tc.sha(HERE/f) for f in ('servo_run.py','servo_probe.py','servo_plan.md')},
                mujoco=MJ.__version__,numpy=np.__version__,wheel_names=WHEELS,
                independent=False,physical_transfer=False)


def digest(arrays):
    h=sha256()
    for a in arrays:
        h.update(str((a.shape,a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def phase_table(c,sim,tag,stamps,loads):
    zero=c['bounds'][3]
    breaks=[c['anchor'],c['switch'],c['switch']+100*MS,zero,c['stand'],
            zero+200*MS,zero+1500*MS,c['end']]
    names=['before','entry','drive','transition','brake','return','late']
    r=recipe(tag)
    ns=sim['t_ns']
    dq=sim['dq'][:-1,3::4]
    tau=sim['tau'][:-1,3::4]
    passive=np.where((ns[:-1]<zero)&r['stop'],1.,r['passive'])
    rows=[]
    for name,lo,hi in zip(names,breaks,breaks[1:]):
        require(hi>lo,'unsupported tail')
        dt=np.maximum(0,np.minimum(hi,ns[1:])-np.maximum(lo,ns[:-1]))*1e-9
        mask=(stamps>=lo)&(stamps<hi)
        normal=loads[mask,2:6]
        shear=loads[mask,6:10]
        mu=loads[mask,0]
        require(len(mu)>0 and dt.sum()>0,'missing contact period')
        for j,wheel in enumerate(WHEELS):
            touch=normal[:,j]>1.
            ratio=shear[touch,j]/(mu[touch]*normal[touch,j])
            rows.append(dict(case=c['name'],arm=tag,phase=name,wheel=wheel,
                n=len(mu),active_n=int(touch.sum()),duration_s=float(dt.sum()),
                normal_N=float(normal[:,j].mean()),other_N=float(loads[mask,1].mean()),
                mean_mu=float(mu.mean()),p95_util=float(np.percentile(ratio,95)) if len(ratio) else None,
                motor_J=float((dq[:,j]*tau[:,j]*dt).sum()),
                passive_loss_J=float((dq[:,j]**2*passive*dt).sum())))
    return rows


def summarize(name,tag,sc,b):
    sign=np.sign(sc['real_end_deg'])
    return dict(case=name,arm=tag,real_end=sc['real_end_deg'],sim_end=sc['sim_end_deg'],
                end_error=sc['error_deg'],yaw_rmse=sc['yaw_rmse_deg'],
                cruise_excess=sign*(b['sim']['cruise_deg_s']-b['real']['cruise_deg_s']),
                at_zero=sign*b['error_before_zero_deg'],extra_return=-sign*b['brake_delta_error_deg'],
                wheel_rmse=sc['wheel_dq_rmse_rad_s'],leg_rmse=sc['leg_q_rmse_rad'],
                tilt_rmse=sc['tilt_rmse_deg'],tilt_max=sc['tilt_error_max_deg'],
                gyro_z_rmse=sc['gyro_z_rmse_rad_s'],real_quiet_ms=b['real']['first_quiet_ms'],
                sim_quiet_ms=b['sim']['first_quiet_ms'],tail_still=b['sim']['tail_still'],
                failures='|'.join(sc['screen_failures']),trial_status='aborted')


def run(job):
    name,tag,out=job
    c=tc.load_case(name)
    card,bot=tc.plant()
    r=recipe(tag)
    raw,applied,sim,loads=roll(c,card,bot,tag,c['end'])
    times=c['ticks'][c['warm']:c['warm']+len(raw)]
    before,prefix=history(c,r['lag_ms'])
    metric,v=tc.compare(c['meta'],c['anchor'],c['real'],sim)
    b=trace_metrics(c,v)
    sc=metric['summary']
    row=summarize(name,tag,sc,b)
    if tag in ('base','floor'):
        with np.load(BASE/(name+'.npz'),allow_pickle=False) as old:
            for k,value in v.items():
                np.testing.assert_array_equal(old[k],value)
            np.testing.assert_array_equal(old['sim_mit'],raw)
        require(tc.read(BASE/(name+'.json'))['metrics']['summary']==sc,'SR11 score differs')
    stamps=np.array([x[0] for x in loads],np.int64)
    forces=np.array([x[1:] for x in loads])
    zero=c['bounds'][3]
    ns=sim['t_ns']
    def states(stop):
        return digest([sim[k][ns<stop] for k in ('t_ns','q','dq','quat_xyzw','gyro','tau')]
                      +[x[times<stop] for x in (raw,applied)])
    prefix_proof=states(zero)
    curve=out/f'{name}-{tag}.npz'
    np.savez(curve,**v,raw=raw,applied=applied,ticks=times-c['anchor'],zero=zero-c['anchor'],
             contact_ns=stamps-c['anchor'],forces=forces)
    descriptor=dict(base=card['profiles']['ref_j']['fingerprint'],recipe=r,initial_ns=int(c['t0']),
                    zero_ns=int(zero),stand_ns=int(c['stand']),history_sha256=digest([before,prefix]),
                    history_first_ns=int(before[0]),clock_and_model_sha256=tc.sha(HERE/'servo_probe.py'))
    rec=dict(descriptor=descriptor,
             variant_sha256=sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest(),
             metrics=metric,braking=b,summary=row,sha256=tc.sha(curve),
             state_prefix_sha256=prefix_proof,full_sha256=states(c['end']+1),
             source_sha256=c['meta']['native_sha256'],solver_steps=len(ns)-1,
             contact_steps=len(stamps),replayed=True,physical_transfer=False,independent=False)
    write(curve.with_suffix('.json'),rec)
    print(name,tag,'end %.3f yaw %.3f wheel %.3f return %.3f'%(row['end_error'],row['yaw_rmse'],
         row['wheel_rmse'],row['extra_return']),flush=True)
    return rec,phase_table(c,sim,tag,stamps,forces)


def table(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out):
    frozen=inputs()
    out.mkdir(exist_ok=False)
    write(out/'contract.json',frozen)
    with ProcessPoolExecutor(8) as pool:
        results=list(pool.map(run,[(n,k,out) for n in tc.CASES for k in ARMS]))
    require(inputs()==frozen,'input drift')
    for name in tc.CASES:
        sub={r['summary']['arm']:r for r,_ in results if r['summary']['case']==name}
        require(sub['floor']['full_sha256']==sub['base']['full_sha256'],'negative control differs')
        for tag in ARMS:
            if tag.endswith('_stop'):
                require(sub[tag]['state_prefix_sha256']==sub['base']['state_prefix_sha256'],'prefix differs')
    table(out/'逐次误差.csv',[r['summary'] for r,_ in results])
    table(out/'分段接触与做功.csv',[row for _,phases in results for row in phases])
    write(out/'index.json',dict(files={p.name:tc.sha(p) for p in sorted(out.iterdir())},
                               physical_transfer=False,independent=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',nargs='?',type=Path,default=ROOT/'驱动与接触')
    main(parser.parse_args().output)
