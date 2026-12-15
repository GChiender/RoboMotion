"""Isolate an effective MIT delay on four hips without shifting measured data."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from experiment import (dyn, read, sha, write, native, MS, MJ, compare, enrich, phase_metrics,
                        windows_checked, observe, edge_results, check_heart, Observer, build)
from sensitivity import variant
from delay import half_step

HIPS=[j for j,name in enumerate(dyn.JOINTS) if name.endswith('_hip_joint')]


def estimate(source,window):
    meta,w=native(source,'A')
    inputs,_=windows_checked(meta,w,window)
    at=window['release']
    real=inputs[5]
    x=real['tj']-at
    sel=(x>=-30*MS)&(x<30*MS)
    i=x.searchsorted(0)-1
    k=inputs[3].searchsorted(at)
    old,new=inputs[4][k-1:k+1]
    if (not np.all(old[HIPS,3]==500) or np.any(new[HIPS,3])
            or not np.array_equal(old[HIPS,1:3],new[HIPS,1:3])
            or not np.array_equal(old[HIPS,4:6],new[HIPS,4:6])):
        raise ValueError('ambiguous hip release')
    values={}
    for j in HIPS:
        step=(real['q'][i,j]-old[j,0])*old[j,3]
        values[dyn.JOINTS[j]]=half_step(x[sel],real['tau'][sel,j],step)
    value=int(np.rint(np.median(list(values.values()))))
    if not 0<value<=dyn.MAX_DELAY_MS:
        raise ValueError("ineligible effective shift")
    return values,value


class BellyObserver(Observer):
    def __init__(self,model,t0,release):
        super().__init__(model,t0,release)
        self.belly=model.geom('base_link_0').id
        self.forces=[]

    def mj_step(self,m,d):
        n=len(self.buf)
        super().mj_step(m,d)
        if len(self.buf)==n:
            return
        normal=0.
        for j,c in enumerate(d.contact):
            if self.floor in c.geom and self.belly in c.geom:
                MJ.mj_contactForce(m,d,j,self.wrench)
                normal+=self.wrench[0]
        self.forces.append(normal)


def measure(job):
    source,root,study,levels,case,kind,shift=job
    folder=root/'髋轴响应'
    profile=kind+('_lag' if shift==4 else f'_lag{shift}' if shift else '_check')
    windows=study['windows']
    cfg=study['frozen_support']
    prior_dir=root if kind=='support' else root/'约束灵敏度'
    ref=read(prior_dir/f'{case}-{kind}.json')
    meta,w=native(source,'A' if case in windows else case)
    anchor=ref['anchor_ns']
    if case in windows:
        spec=windows[case]
        inputs,proof=windows_checked(meta,w,spec)
        spans=spec['spans']
    else:
        proof,inputs=observe(w,meta,anchor,6 if case=='C' else 0)
        if inputs is None:
            raise ValueError(proof)
        spans=[('rise6' if case=='C' else 'turn',anchor,inputs[1]+1)]
    digest=hashlib.sha256(inputs[3].tobytes()+inputs[4].tobytes()).hexdigest()
    if digest!=ref['window']['command_sha256'] or ref['input_sha256']!=meta['native_sha256']:
        raise ValueError('changed recording')
    factory=dyn.load_model(meta['urdf'])
    robot=(build(factory,cfg,'support',levels['calf']) if kind=='support'
           else variant(factory,cfg,'both',levels))
    if dyn.model_fingerprint(robot)!=ref['fingerprint']:
        raise ValueError('changed dynamics model')
    params={n:dict(delay_ms=shift if j in HIPS else 0,extra_damping_nm_s_rad=0)
            for j,n in enumerate(dyn.JOINTS)}
    start,stop=inputs[:2]
    hist=dyn.inputs(dict(w,t0_ns=start,t1_ns=stop),history_ns=shift*MS)
    off=hist[7]
    check_heart(w['raw_target'][off:off+len(hist[3]),:,6])
    np.testing.assert_array_equal(hist[4][-len(inputs[4]):],inputs[4])
    for key,value in inputs[2].items():
        np.testing.assert_array_equal(hist[2][key],value)
    if case in windows:
        obs=BellyObserver(robot.model,start,spec['release'])
        with patch.object(dyn,'mj',obs):
            sim=dyn.simulate(robot,*hist[:5],parameters=params)
        trace,residual=obs.finish(sim,spec['release'])
        trace['trace_belly_N']=np.asarray(obs.forces)
    else:
        sim=dyn.simulate(robot,*hist[:5],parameters=params)
        trace,residual={},None
    if shift:
        for j,n in enumerate(dyn.JOINTS):
            index=hist[3].searchsorted(sim['t_ns']-params[n]['delay_ms']*MS,'right')-1
            np.testing.assert_array_equal(sim['effective_command_index'][:,j],index)
    metrics,v=compare(meta,anchor,inputs[5],sim)
    enrich(v,anchor,inputs[5],sim)
    phases={p:phase_metrics(v,left-anchor,right-anchor) for p,left,right in spans}
    if not shift and phases!=ref['phases']:
        raise ValueError("repeatability mismatch")
    for key in list(v):
        if '_geometry_' in key:
            v.pop(key)
    v.update(trace)
    dest=folder/f'{case}-{profile}.npz'
    np.savez_compressed(dest,**v)
    result=dict(name=case,condition=profile,anchor_ns=anchor,window=dict(proof,command_sha256=digest),
                curve=dest.name,sha256=sha(dest),phases=phases,metrics=metrics,fingerprint=ref['fingerprint'],
                input_sha256=meta['native_sha256'],parameters=params,prehistory_start_ns=int(hist[3][0]),
                max_abs_moment_residual_nm=residual)
    if case in windows:
        result['release_ns']=spec['release']
        result['edges']={p:edge_results(w,inputs,sim,left,right) for p,left,right in spans
                         if p in ('rise','sit','release')}
    if 'status' in ref:
        result['status']=ref['status']
    path=dest.with_suffix('.json')
    write(path,result)
    print(case,profile,flush=True)
    return case,profile,sha(path)


def at_step(job):
    dt=250000 if job[-2].endswith('_half') else 500000
    with patch.object(dyn,'STEP_NS',dt):
        return measure(job)


def main(source,root):
    stage=root/'约束灵敏度'
    prev=read(stage/'index.json')
    study=read(root/'study.json')
    if (prev['source']!=sha(root/'index.json') or
            read(root/'index.json')['study_sha256']!=sha(root/'study.json')):
        raise ValueError("source drift")
    values,shift=estimate(source,study['windows']['A0'])
    dest=root/'髋轴响应'
    dest.mkdir(exist_ok=False)
    report=dict(code={n:sha(Path(__file__).with_name(n)) for n in ['delay.py','hip_probe.py']},
                source=sha(stage/'index.json'),reference='A0',half_step_ms=values,
                effective_delay_ms=shift,table={})
    tasks=[(source,root,study,prev['levels'],case,kind,d)
           for case in prev['table'] for kind in ('support','both')
           for d in ([0,shift] if case=='A3' else [shift])]
    if shift!=4:
        raise ValueError("A0 readback changed; review the sensitivity grid")
    for case in study['windows']:
        tasks.extend([(source,root,study,prev['levels'],case,'both',3),
                      (source,root,study,prev['levels'],case,'both_half',shift)])
    with ProcessPoolExecutor(max_workers=7) as pool:
        for case,profile,digest in pool.map(at_step,tasks):
            report['table'].setdefault(case,{})[profile]=digest
    write(dest/'index.json',report)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
