"""SR7: same-clock passive dynamics sensitivity on archived P30W records.

This module does not open a controller or mutate any source models. Each job
has a private model. The observer reads the Euler step data without callbacks.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'cycles')]
from replay_cycles import read, enrich, edge_results as _edge_results
from study import (LEG, dyn, NS, MS, sha, write, audit, init_time, check_imu, check_heart,
                   compare, observe, quaternion_at, support_model)
from cycle import phase_metrics, boundaries
from passive import static_scale, require_damping

MJ=dyn.mj
PROFILES=('factory','support','viscous','dry','firm')
CALF=[j for j,n in enumerate(dyn.JOINTS) if n.endswith('_calf_joint')]
FR=dyn.JOINTS.index('FR_calf_joint')
SIDE=('FL','RL','FR','RR')


def edge_results(w,inputs,sim,at,stop):
    # Restrict feedback *and* command horizon before classifying an onset.
    # Otherwise an opposite crossing confirmed later changes "truncated".
    t0,t1,initial,stamps,cmd,real,ages,offset=inputs
    end=min(t1,stop-1)
    n=stamps.searchsorted(end,side='right')
    bounded=(t0,end,initial,stamps[:n],cmd[:n],real,ages,offset)
    return _edge_results(w,bounded,sim,at,stop)


def native(source,name):
    path=source/'输入'/f'{name}.npz'
    meta=read(path.with_suffix('.json'))
    if sha(path)!=meta['native_sha256']:
        raise ValueError("native data changed")
    with np.load(path,allow_pickle=False) as data:
        w=dict(data)
    for key,expected in [('joint_names',dyn.JOINTS),('target_fields',dyn.TARGET_FIELDS),
                         ('imu_fields',dyn.IMU_FIELDS)]:
        if not np.array_equal(w[key],expected):
            raise ValueError("unexpected schema")
    return meta,w


def release_windows(meta,w,previous):
    t=w['raw_target_send_ns']
    c=w['raw_target']
    kp=c[:,LEG,3]
    ids=np.flatnonzero((kp[:-1]==500).all(axis=1)&(kp[1:]==0).all(axis=1))+1
    if len(ids)!=4 or previous['input']!=meta:
        raise ValueError("unexpected capture")
    pose=np.isclose(c[:,LEG,0],np.tile([0,.8,-1.5],4),atol=1e-10,rtol=0).all(axis=1)
    sit=np.flatnonzero(pose[:-1]&~pose[1:])+1
    if len(sit)!=4:
        raise ValueError('ambiguous sit phases')
    result={}
    for i,k in enumerate(ids):
        label=f'A{i}'
        release=int(t[k])
        if i:
            b=boundaries(t,c,meta['anchors'][i-1])
            if b!=previous['results'][label]['phase_board_ns'][:4]:
                raise ValueError("phase drift")
        else:
            b=[int(t[sit[0]]),release]
        if (b[-2:]!=[int(t[sit[i]]),release] or not (kp[sit[i]:k]==500).all()
                or not np.allclose(c[k-1,LEG,0],np.tile([0,3.1,-2.5],4),atol=1e-10,rtol=0)):
            raise ValueError("invalid release")
        end=release+(300 if i==1 else 1200)*MS
        require_damping(t,c,release,end)
        spans=list(zip((['rise','hold'] if i else [])+['sit','release'],b,b[1:]+[release+300*MS]))
        if end>release+300*MS:
            spans.append(('late',release+300*MS,end))
        result[label]=dict(anchor=b[0],release=release,stop=end,spans=spans)
    return result


def windows_checked(meta,w,window,restart=False):
    a=window['release'] if restart else window['anchor']
    t0=init_time(w,meta,a)
    stop=window['stop']
    proof=audit(w,t0,stop)
    if proof['issues']:
        raise ValueError(proof['issues'])
    inputs=dyn.inputs(dict(w,t0_ns=t0,t1_ns=stop))
    check_imu(inputs[5]['tu'],inputs[5]['imu'])
    k=inputs[7]
    check_heart(w['raw_target'][k:k+len(inputs[3]),:,6])
    proof.update(t0_ns=t0,end_ns=stop,ages=inputs[6],
                 command_sha256=hashlib.sha256(inputs[3].tobytes()+inputs[4].tobytes()).hexdigest())
    return inputs,proof


def static_reference(robot,real,release):
    # Only the A0 quiescent interval is eligible. No simulation result tunes this value.
    t=real['tj']-release
    select=(t>=800*MS)&(t<1200*MS)&(t<=real['tu'][-1]-release)
    x=t[select]
    peak=float(abs(real['dq'][select][:,LEG]).max())
    if (x[0]>804*MS or x[-1]<1193*MS or peak>.02
            or x[0]<real['tu'][0]-release or x[-1]>real['tu'][-1]-release):
        raise ValueError('static reference not covered or still moving')
    quat=real['imu'][:,6:10]
    quat=quaternion_at(real['tu']-release,quat/np.linalg.norm(quat,axis=1,keepdims=True),x)
    m=robot.model
    d=MJ.MjData(m)
    ids=[m.joint(n).id for n in dyn.JOINTS]
    qi,vi=m.jnt_qposadr[ids],m.jnt_dofadr[ids]
    rows=[]
    for attitude,q in zip(quat,real['q'][select]):
        d.qpos[:3]=[0,0,2.]
        d.qpos[qi]=q
        d.qpos[3:7]=attitude[[3,0,1,2]]
        # Only the zero-velocity gravity term; ground plane intentionally out of reach.
        MJ.mj_fwdPosition(m,d)
        MJ.mj_fwdVelocity(m,d)
        if d.ncon!=0 or d.qvel.any():
            raise ValueError("invalid gravity-only check")
        rows.append(d.qfrc_bias[vi[CALF]].copy())
    return dict(start_ns=release+800*MS,stop_exclusive_ns=release+1200*MS,n=len(x),
                peak_leg_speed=peak,calf_bias_median_nm=np.median(rows,axis=0).tolist(),
                reported_tau_median_nm=np.median(real['tau'][select][:,CALF],axis=0).tolist(),
                reference_nm=static_scale(np.asarray(rows)))


def build(factory,cfg,kind,level):
    if kind not in PROFILES or not np.isfinite(level) or level<=0:
        raise ValueError("unknown trial condition")
    if kind=='factory':
        return factory
    ref=support_model(factory,'support',cfg)
    if kind=='support':
        return ref
    src=Path(factory.sources['urdf'])
    xml=dyn.model_xml(ET.parse(src).getroot(),src.with_suffix('.xml'),src.with_name('scene.xml'))
    root=ET.fromstring(xml)
    root.find(".//worldbody//geom[@name='base_link_0']").set('euler',f"0 {-cfg['pitch_rad']} 0")
    m=ref.model
    vi=m.jnt_dofadr[[m.joint(dyn.JOINTS[i]).id for i in CALF]]
    damping=m.dof_damping.copy()
    dry=m.dof_frictionloss.copy()
    for i in CALF:
        joint=root.find(f".//worldbody//joint[@name='{dyn.JOINTS[i]}']")
        if kind=='viscous':
            joint.set('damping','2')
        else:
            joint.set('frictionloss',str(level))
            if kind=='firm':
                joint.set('solimpfriction','0.999 0.999 0.001 0.5 2')
                joint.set('solreffriction','0.002 1')
    if kind=='viscous':
        damping[vi]+=1.
    else:
        dry[vi]=level
    spec=ET.tostring(root,encoding='unicode')
    alt=MJ.MjModel.from_xml_string(spec)
    if not (np.array_equal(alt.dof_damping,damping) and np.array_equal(alt.dof_frictionloss,dry)):
        raise ValueError('unexpected passive parameters')
    for key in ('geom_quat','geom_pos','geom_size','body_inertia','body_mass','dof_armature',
                'jnt_axis','jnt_range','actuator_gear','geom_friction'):
        if not np.array_equal(getattr(m,key),getattr(alt,key)):
            raise ValueError(key)
    return replace(factory,model=alt,sources=dict(factory.sources,
                   generated_mjcf_sha256=hashlib.sha256(spec.encode()).hexdigest()))


class Observer:
    """Local delegate used in a single worker; preserve the frozen simulator."""
    def __init__(self,model,t0,release):
        self.release=(release-t0)/NS
        self.dof=model.joint('FR_calf_joint').dofadr[0]
        self.wheel=model.geom('FR_foot_0').id
        self.floor=model.geom('floor').id
        self.fr_leg={model.geom(f'FR_thigh_{i}').id for i in range(4)}
        self.buf=[]
        self.wrench=np.zeros(6)
        self.inertia=np.zeros(model.nv)

    def __getattr__(self,key):
        return getattr(MJ,key)

    def mj_step(self,m,d):
        before=d.time
        MJ.mj_step(m,d)
        if before<self.release-.05:
            return
        wheel=thigh=0.
        for j,c in enumerate(d.contact):
            a,b=c.geom
            if a!=self.floor and b!=self.floor:
                continue
            g=b if a==self.floor else a
            if g==self.wheel or g in self.fr_leg:
                MJ.mj_contactForce(m,d,j,self.wrench)
                if g==self.wheel:
                    wheel+=self.wrench[0]
                else:
                    thigh+=self.wrench[0]
        dof=self.dof
        axis=d.geom_xmat[self.wheel,6:9]
        size=m.geom_size[self.wheel]
        low=d.geom_xpos[self.wheel,2]-size[0]*np.linalg.norm(axis[:2])-size[1]*abs(axis[2])
        friction=(d.efc_type==int(MJ.mjtConstraint.mjCNSTR_FRICTION_DOF))&(d.efc_id==dof)
        dry=d.efc_force[friction].sum()
        MJ.mj_mulM(m,d,self.inertia,d.qacc)
        residual=(self.inertia[dof]+d.qfrc_bias[dof]-d.qfrc_passive[dof]
                  -d.qfrc_actuator[dof]-d.qfrc_constraint[dof])
        self.buf.append([before,wheel,thigh,low*1000,d.qfrc_bias[dof],d.qfrc_passive[dof],
                         d.qfrc_actuator[dof],d.qfrc_constraint[dof],dry,residual])

    def finish(self,sim,at):
        x=np.array(self.buf)
        ix=np.arange(len(sim['t_ns'])-1-len(x),len(sim['t_ns'])-1)
        t=sim['t_ns'][ix]
        residual=float(abs(x[:,9]).max())
        if (residual>1e-6 or np.max(abs(x[:,0]-(t-sim['t_ns'][0])/NS))>1e-8
                or np.max(abs(sim['tau'][ix,FR]-x[:,6]))>1e-8):
            raise ValueError(f"force or time mismatch: {residual}")
        trace=dict(trace_ns=t-at,trace_q=sim['q'][ix,FR],trace_dq=sim['dq'][ix,FR])
        for j,key in enumerate(['wheel_N','thigh_N','wheel_height_mm','bias_nm','viscous_nm',
                                'motor_nm','constraint_nm','dry_nm'],1):
            trace['trace_'+key]=x[:,j]
        return trace,residual


def record(source,out,case,profile,cfg,scale,windows,restart=False):
    label=case+('-local' if restart else '')
    name='A' if case in windows else case
    meta,w=native(source,name)
    factory=dyn.load_model(meta['urdf'])
    if factory.sources['urdf_sha256']!=meta['urdf_sha256']:
        raise ValueError('changed model')
    bot=build(factory,cfg,profile,scale)
    if case in windows:
        window=windows[case]
        inputs,checks=windows_checked(meta,w,window,restart)
        release=window['release']
        anchor=release if restart else window['anchor']
        spans=[s for s in window['spans'] if s[1]>=anchor]
        obs=Observer(bot.model,inputs[0],release)
        with patch.object(dyn,'mj',obs):
            sim=dyn.simulate(bot,*inputs[:5])
        trace,balance=obs.finish(sim,release)
    else:
        if meta['session']!='C':
            raise ValueError('wrong comparison session')
        anchor=meta['anchors'][0]
        checks,inputs=observe(w,meta,anchor,6 if case=='C' else 0)
        if inputs is None:
            raise ValueError(checks)
        checks['command_sha256']=hashlib.sha256(inputs[3].tobytes()+inputs[4].tobytes()).hexdigest()
        sim=dyn.simulate(bot,*inputs[:5])
        trace,balance={},None
        spans=[('rise6' if case=='C' else 'turn',anchor,inputs[1]+1)]
    real=inputs[5]
    metrics,v=compare(meta,anchor,real,sim)
    enrich(v,anchor,real,sim)
    phases={p:phase_metrics(v,left-anchor,right-anchor) for p,left,right in spans}
    for k in list(v):
        if '_geometry_' in k:
            v.pop(k)
    v.update(trace)
    dest=out/f'{label}-{profile}.npz'
    np.savez_compressed(dest,**v)
    row=dict(name=label,condition=profile,anchor_ns=anchor,window=checks,
             input_sha256=meta['native_sha256'],fingerprint=dyn.model_fingerprint(bot),
             curve=dest.name,sha256=sha(dest),phases=phases,metrics=metrics,
             max_abs_moment_residual_nm=balance)
    if case in windows:
        row['release_ns']=release
        row['edges']={k:edge_results(w,inputs,sim,t,end) for k,t,end in spans
                      if k in ('rise','sit','release')}
        if profile in ('factory','support') and not restart and case!='A0':
            prev=read(source/'连续坐站核验/cycles.json')['results'][case]['models'][profile]
            path=source/'连续坐站核验'/prev['curve']
            if prev['fingerprint']!=row['fingerprint'] or sha(path)!=prev['sha256']:
                raise ValueError("prior evidence changed")
            with np.load(path) as prev_v:
                for key in ('sim_tilt','sim_gyro','sim_q','sim_wheel'):
                    axis='state_ns' if key in ('sim_q','sim_wheel') else 'imu_ns'
                    n=prev_v[axis].searchsorted(release-anchor+300*MS-dyn.STEP_NS)
                    np.testing.assert_allclose(v[key][:n],prev_v[key][:n],rtol=0,atol=1e-10)
            row['matches_sr6']=True
    else:
        if case!='C':
            row['status']=meta['trial']['execution_status']
            if row['status']!='aborted':
                raise ValueError("unexpected trial status")
        if profile=='factory' or (case=='C' and profile=='support'):
            old=read(source/'冻结复验'/('C-1-6s.json' if case=='C' else case+'.json'))['models'][profile]
            if (old['fingerprint']!=row['fingerprint'] or old['summary']!=metrics['summary']):
                raise ValueError("prior C result drift")
            row['matches_sr5']=True
    write(dest.with_suffix('.json'),row)
    print(label,profile,'ok',flush=True)
    return row


def run(job):
    return record(*job)


def main(source,out):
    previous=read(source/'连续坐站核验/cycles.json')
    cfg_path=source/'冻结复验/support_A1.json'
    if sha(cfg_path)!=previous['config_sha256']:
        raise ValueError("support version changed")
    cfg=read(cfg_path)
    extra=['C',*[path.stem for path in sorted((source/'输入').glob('原地*60度_*.json'))]]
    if len(extra)!=5:
        raise ValueError("missing turn")
    inputs={}
    checked={}
    for name in ['A',*extra]:
        m=read(source/'输入'/f'{name}.json')
        for p,h in m['sha256'].items():
            if p not in checked:
                checked[p]=sha(Path(p))
            if checked[p]!=h:
                raise ValueError(p)
        inputs[name]=m['native_sha256']
    meta,w=native(source,'A')
    windows=release_windows(meta,w,previous)
    first=windows['A0']
    base_data,proof=windows_checked(meta,w,first)
    scale=static_reference(dyn.load_model(meta['urdf']),base_data[5],first['release'])
    out.mkdir(parents=True,exist_ok=False)
    files=[*HERE.glob('*.py'),*(Path(sys.modules[k].__file__) for k in
           ('cycle','replay_cycles','study','support','admission','dynamics','dynamics_score',
            'joint_response','replay_right_ground','replay'))]
    manifest=dict(static=scale,profile_order=PROFILES,frozen_support=cfg,windows=windows,inputs=inputs,
                  code={p.name:sha(p) for p in files},urdf=meta['urdf'],mujoco=MJ.__version__)
    write(out/'study.json',manifest)
    tasks=[(source,out,case,p,cfg,scale['reference_nm'],windows,restart)
           for case in [*windows,*extra] for restart in ([False,True] if case in windows else [False])
           for p in PROFILES]
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows=list(pool.map(run,tasks))
    all_results={}
    for row in rows:
        cases=all_results.setdefault(row['name'],{})
        cases[row['condition']]=row
    for name,results in all_results.items():
        if (tuple(results)!=PROFILES or len({r["window"]["command_sha256"] for r in results.values()})!=1):
            raise ValueError("profile coverage or commands differ")
    write(out/'index.json',dict(study_sha256=sha(out/'study.json'),
          table={k:{p:sha(out/Path(r['curve']).with_suffix('.json')) for p,r in v.items()}
                 for k,v in all_results.items()}))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
