"""Reproduce the A-session development cycles. No control interfaces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from study import (LEG, MS, NS, audit, compare, dyn, quaternion_at, sha, write, timing,
                   init_time, check_heart, check_imu, support_model)
from cycle import boundaries, gravity, constrain_edge, damping_only, phase_metrics

PHASES = ['rise','hold','sit','damping']


def read(path):
    return json.loads(path.read_bytes())


def enrich(v, anchor, real, sim):
    x=sim['t_ns']-anchor
    use=real['tu']>=anchor
    imu=real['imu'][use]
    t=v['imu_ns']
    q=quaternion_at(x,sim['quat_xyzw'],t)
    v['real_gyro']=imu[:,3:6]
    v['sim_gyro']=np.column_stack([np.interp(t,x,y) for y in sim['gyro'].T])
    v['real_quat']=imu[:,6:10]
    v['sim_quat']=q
    g,h=gravity(v['real_quat']),gravity(q)
    for label,up in [('real',g),('sim',h)]:
        v[label+'_roll']=np.degrees(np.arctan2(up[:,1],up[:,2]))
        v[label+'_pitch']=np.degrees(np.arcsin(np.clip(-up[:,0],-1,1)))
    v['gravity_error_deg']=np.degrees(np.arccos(np.clip((g*h).sum(axis=1),-1,1)))
    v['sim_xyz']=np.column_stack([np.interp(t,x,y) for y in sim['base_xyz'].T])
    # Measured positions for a separate geometry check, never fed to the propagator.
    for label,times,values in [('real',real['tj']-anchor,real['q']),('sim',x,sim['q'])]:
        valid=(t>=times[0])&(t<=times[-1])
        v[label+'_geometry_valid']=valid
        v[label+'_geometry_q']=np.column_stack([np.interp(t,times,y) for y in values.T])
        v[label+'_geometry_q'][~valid]=np.nan


def edge_results(w,inputs,sim,at,stop):
    result=timing(w,inputs,sim,at)
    result['joints']=[constrain_edge(row,at,stop) for row in result['joints']]
    return result


def target_reset(w,at):
    prev=w['send_ns'].searchsorted(at)-1
    stamps=w['raw_target_send_ns']
    k=stamps.searchsorted(at)
    q=w['raw_target'][:,LEG,0]
    def peak(x):
        return float(abs(x).max())
    return dict(age_ms=(at-int(w['send_ns'][prev]))/MS,
                target_vs_last_q_rad=peak(q[k]-w['q'][prev,LEG]),
                target_step_rad=peak(q[k]-q[k-1]),
                target_next_100ms_rad=peak(q[k:stamps.searchsorted(at+100*MS)]-q[k]))


def verify_prefix(frozen, profile, fingerprint, v, old):
    snapshot=old['models'][profile]
    path=frozen/snapshot['curves']
    if snapshot['fingerprint']!=fingerprint or sha(path)!=snapshot['curves_sha256']:
        raise ValueError("frozen baseline changed")
    # At the former terminal time the last shortened substep may differ.
    counts={}
    with np.load(path) as data:
        for key in data.files:
            t='state_ns' if key.endswith(('_q','_wheel')) or key=='state_ns' else 'imu_ns'
            n=int(np.searchsorted(data[t],9*NS-dyn.STEP_NS))
            counts[t]=n
            if not n or not np.allclose(data[key][:n],v[key][:n],atol=1e-10,rtol=0):
                raise ValueError(f"changed trajectory prefix: {key}")
    return counts


def evaluate(job):
    source, out, n=job
    meta=read(source/'输入/A.json')
    frozen=source/'冻结复验'
    cfg=read(frozen/'support_A1.json')
    with np.load(source/'输入/A.npz',allow_pickle=False) as data:
        w=dict(data)
    if not (np.array_equal(w['joint_names'],dyn.JOINTS)
            and np.array_equal(w['target_fields'],dyn.TARGET_FIELDS)
            and np.array_equal(w['imu_fields'],dyn.IMU_FIELDS)):
        raise ValueError("changed native schema")
    a=meta['anchors'][n-1]
    old=read(frozen/f'A-{n}-9s.json')
    if old['input_sha256']!=meta['native_sha256'] or old['audit']['anchor_ns']!=a:
        raise ValueError("wrong baseline input")
    result=dict(anchor_ns=a,models={})
    try:
        b=boundaries(w['raw_target_send_ns'],w['raw_target'],a)
        stop=b[-1]+300*MS
        result.update(phase_board_ns=b+[stop],pre_2s=audit(w,a-2*NS,a),
                      post_2s=audit(w,b[-1],b[-1]+2*NS),reset=target_reset(w,b[2]),
                      integration=audit(w,a,stop))
        damping_only(w["raw_target_send_ns"],w["raw_target"],b[-1],stop)
        t0=init_time(w,meta,a)
        inputs=dyn.inputs(dict(w,t0_ns=t0,t1_ns=stop))
        real=inputs[5]
        check_imu(real['tu'],real['imu'])
        offset=inputs[7]
        check_heart(w['raw_target'][offset:offset+len(inputs[3]),:,6])
        if result['integration']['issues']:
            raise ValueError("failed audit")
        result.update(t0_ns=t0,initial_ages_ns=inputs[6],mit_sequence_ok=True)
    except ValueError as error:
        return f'A{n}', dict(result,rejected=str(error))
    factory=dyn.load_model(meta['urdf'])
    if factory.sources['urdf_sha256']!=meta['urdf_sha256']:
        raise ValueError('changed model')
    for name,robot in [('factory',factory),('support',support_model(factory,'support',cfg))]:
        sim=dyn.simulate(robot,*inputs[:5])
        metrics,v=compare(meta,a,real,sim)
        fp=dyn.model_fingerprint(robot)
        counts=verify_prefix(frozen,name,fp,v,old)
        enrich(v,a,real,sim)
        phases={p:phase_metrics(v,left-a,right-a)
                for p,left,right in zip(PHASES,b,b[1:]+[stop])}
        edges={p:edge_results(w,inputs,sim,t,end)
               for p,t,end in zip(PHASES,b,b[1:]+[stop]) if p!='hold'}
        path=out/f'A{n}-{name}.npz'
        np.savez_compressed(path,**v)
        result['models'][name]=dict(fingerprint=fp,curve=path.name,sha256=sha(path),
                 verified_prefix=counts,phases=phases,whole=metrics,edges=edges)
        print(path.name,[(p,round(m['tilt_rmse_deg'],3),round(m['gravity_rmse_deg'],3))
                          for p,m in phases.items()],flush=True)
    return f'A{n}',result


def main(source,out):
    meta=read(source/'输入/A.json')
    cfg=source/'冻结复验/support_A1.json'
    if (len(meta['anchors'])!=3 or sha(source/'输入/A.npz')!=meta['native_sha256']
            or read(cfg)['a_sha256']!=meta['native_sha256']
            or read(cfg)['a1_board_ns']!=meta['anchors'][0]
            or any(sha(Path(path))!=expected for path,expected in meta['sha256'].items())):
        raise ValueError("input provenance mismatch")
    out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=dict(pool.map(evaluate,[(source,out,n) for n in (1,2,3)]))
    write(out/'cycles.json',dict(input=meta,config_sha256=sha(cfg),mujoco=dyn.mj.__version__,
              code_sha256={p.name:sha(p) for p in [HERE/'cycle.py',HERE/'replay_cycles.py',
                   HERE.parent/'study.py',HERE.parent/'admission.py',HERE.parent/'support.py',
                   *(Path(sys.modules[k].__file__) for k in ('dynamics','dynamics_score','joint_response',
                                                             'replay_right_ground','replay'))]},
              joint_names=list(dyn.JOINTS),results=rows))
    if not all(r['models'] for r in rows.values()):
        raise SystemExit("Rejected cycles retained in cycles.json")


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    main(args.source,args.out)
