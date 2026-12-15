"""SR8 replay from one initial state. Never refit against the other records."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from fit import (HERE, HIPS, REAR, dyn, model, prepare, read, write, sha, native, history,
                 sample, windows_checked, require_damping)
from experiment import observe, compare, enrich, phase_metrics, edge_results
from metrics import MS, travel

VARIANTS=['baseline','inertia','damping','all_hips','inertia_half']


def fixed(source,root):
    base,spec,cfg,study=prepare(source)
    prev=source/'卸力与髋轴复验'
    frozen=read(root/'frozen.json')
    for path,expected in [(prev/'离线候选.json',frozen['SR7_sha256']),
        (prev/'study.json',frozen['study_sha256']),(root/'search.json',frozen['search_sha256']),
        *((HERE/n,h) for n,h in frozen['fit_code'].items())]:
        if sha(path)!=expected:
            raise ValueError(f'changed {path}')
    profiles=frozen['profiles']
    if (profiles['combined']!=profiles['inertia'] or frozen['record_sha256']!=study['inputs']['A']
            or frozen['offset_ns']!=study['windows']['A0']['release']):
        raise ValueError("different calibration, reconsider comparison")
    return base,spec,cfg,study,profiles


def measure(job):
    source,root,case,kind,ref_hash=job
    base,spec,cfg,study,profiles=fixed(source,root)
    ref_path=source/'卸力与髋轴复验'/'髋轴响应'/f'{case}-both_lag.json'
    if sha(ref_path)!=ref_hash:
        raise ValueError('SR7 trace hash')
    ref=read(ref_path)
    window=study['windows'].get(case)
    name='A' if window else case
    meta,w=native(source,name)
    if meta['urdf_sha256']!=cfg['urdf_sha256'] or study['inputs'][name]!=meta['native_sha256']:
        raise ValueError('model or input mismatch')
    if window:
        anchor=window['anchor']
        inputs,proof=windows_checked(meta,w,window)
        spans=window['spans']
        release=window['release']
        require_damping(w['raw_target_send_ns'],w['raw_target'],release,window['stop'])
    else:
        anchor=meta['anchors'][0]
        proof,inputs=observe(w,meta,anchor,6 if case=='C' else 0)
        if inputs is None:
            raise ValueError(proof)
        spans=[('rise6' if case=='C' else 'turn',anchor,inputs[1]+1)]
    digest=hashlib.sha256(inputs[3].tobytes()+inputs[4].tobytes()).hexdigest()
    if (digest!=ref['window']['command_sha256'] or ref['input_sha256']!=meta['native_sha256']
            or ref['anchor_ns']!=anchor or cfg['effective_parameters']!=ref['parameters']):
        raise ValueError('changed replay')
    hist=history(w,inputs)
    for key,val in inputs[2].items():
        np.testing.assert_array_equal(hist[2][key],val)
    profile=profiles[kind.removesuffix('_half')]
    robot=model(base,spec,profile['added_j'],profile['added_b'],profile.get('all_hips',False))
    if dyn.model_fingerprint(robot)!=profile['fingerprint']:
        raise ValueError('changed parameters')
    step=cfg['nominal_step_ns']//(2 if kind.endswith('_half') else 1)
    with patch.object(dyn,'STEP_NS',step):
        fingerprint=dyn.model_fingerprint(robot)
        sim=dyn.simulate(robot,*hist[:5],parameters=cfg['effective_parameters'])
    if np.diff(sim['t_ns']).max()>step:
        raise ValueError('integration grid')
    for j,n in enumerate(dyn.JOINTS):
        idx=hist[3].searchsorted(sim['t_ns']-cfg['effective_parameters'][n]['delay_ms']*MS,'right')-1
        np.testing.assert_array_equal(sim['effective_command_index'][:,j],idx)
    real=inputs[5]
    metrics,v=compare(meta,anchor,real,sim)
    enrich(v,anchor,real,sim)
    phases={p:phase_metrics(v,a-anchor,b-anchor) for p,a,b in spans}
    v={k:x for k,x in v.items() if '_geometry_' not in k}
    j=real['tj']>=anchor
    np.testing.assert_array_equal(real['tj'][j]-anchor,v['state_ns'])
    for field in ('dq','tau'):
        v['real_hip_'+field]=real[field][j][:,HIPS]
        v['sim_hip_'+field]=sample(sim,real['tj'][j],field,HIPS)
    result=dict(name=case,condition=kind,anchor_ns=anchor,window=dict(proof,command_sha256=digest),
                input_sha256=meta['native_sha256'],fingerprint=fingerprint,step_ns=step,
                phases=phases,metrics=metrics,prehistory_start_ns=int(hist[3][0]),
                history_sha256=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest())
    if window:
        result['release_ns']=release
        result['edges']={p:edge_results(w,inputs,sim,a,b) for p,a,b in spans if p in ('rise','sit','release')}
        t=v['state_ns']-(release-anchor)
        result['travel_ns']={dyn.JOINTS[i]:{k:travel(t,v[k+'_q'][:,ix],sgn) for k in ('real','sim')}
                              for i,ix,sgn in zip(REAR,[3,9],[-1,1])}
    if 'status' in ref:
        result['status']=ref['status']
    if kind=='baseline':
        for tag in ['phases','metrics','edges','fingerprint','prehistory_start_ns']:
            if result.get(tag)!=ref.get(tag):
                raise ValueError(f'{case} SR7 {tag} failed repeatability')
    path=root/'curves'/f'{case}-{kind}.npz'
    np.savez_compressed(path,**v)
    result.update(curve=path.name,sha256=sha(path))
    write(path.with_suffix('.json'),result)
    print(case,kind,flush=True)
    return case,kind,sha(path.with_suffix('.json'))


def main(source,root):
    _,_,_,study,profiles=fixed(source,root)
    prev=source/'卸力与髋轴复验'/'髋轴响应'/'index.json'
    refs=read(prev)['table']
    raw={}
    for name in study['inputs']:
        for p,h in read(source/'输入'/f'{name}.json')['sha256'].items():
            if raw.setdefault(p,h)!=h:
                raise ValueError('source conflict')
    for p,h in raw.items():
        if sha(Path(p))!=h:
            raise ValueError(f'changed original: {p}')
    cases=list(study['windows'])+[k for k in study['inputs'] if k!='A']
    jobs=[(source,root,c,k,refs[c]['both_lag']) for c in cases for k in VARIANTS]
    frozen_hash=sha(root/'frozen.json')
    (root/'curves').mkdir(exist_ok=False)
    table={c:{} for c in cases}
    with ProcessPoolExecutor(8) as pool:
        for c,k,h in pool.map(measure,jobs):
            table[c][k]=h
    if sha(root/'frozen.json')!=frozen_hash:
        raise ValueError('changed frozen profiles')
    write(root/'index.json',dict(table=table,raw=raw,frozen_sha256=frozen_hash,SR7_index=sha(prev),
                                code_sha256=sha(Path(__file__)),joints=list(dyn.JOINTS)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
