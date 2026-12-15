"""SR8. Fit only the 200 ms A0 release. No network, device or controller access."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from metrics import fit_score, MS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'passive'))
from sensitivity import variant
from experiment import MJ, dyn, sha, read, write, native, windows_checked, check_heart
from passive import require_damping

REAR=[dyn.JOINTS.index(n+'_hip_joint') for n in ('RL','RR')]
HIPS=[i for i,n in enumerate(dyn.JOINTS) if n.endswith('_hip_joint')]


def xml_template(bot,cfg):
    """Recreate the exact frozen SR7 XML before varying any parameters."""
    src=Path(bot.sources['urdf'])
    template=dyn.model_xml(ET.parse(src).getroot(),src.with_suffix('.xml'),src.with_name('scene.xml'))
    root=ET.fromstring(template)
    root.find(".//worldbody//geom[@name='base_link_0']").set('euler',f"0 {-cfg['support']['pitch_rad']} 0")
    for name in cfg['friction']['axes']:
        node=root.find(f".//worldbody//joint[@name='{name}']")
        node.set('frictionloss',str(cfg['gravity_scale'][name.split('_')[1]]))
        node.set('solimpfriction',' '.join(map(str,cfg['friction']['solimp'])))
        node.set('solreffriction',' '.join(map(str,cfg['friction']['solref'])))
    spec=ET.tostring(root,encoding='unicode')
    if hashlib.sha256(spec.encode()).hexdigest()!=bot.sources['generated_mjcf_sha256']:
        raise ValueError('SR7 source XML mismatch')
    return spec


def prepare(source):
    prev=source/'卸力与髋轴复验'
    cfg=read(prev/'离线候选.json')
    study=read(prev/'study.json')
    if (sha(Path(cfg['urdf']))!=cfg['urdf_sha256'] or sha(prev/'study.json')!=read(prev/'index.json')['study_sha256']
            or cfg['mujoco']!=MJ.__version__ or cfg['nominal_step_ns']!=dyn.STEP_NS):
        raise ValueError("changed SR7 inputs")
    for name,value in cfg['effective_parameters'].items():
        if value!={'delay_ms':4 if name.endswith('_hip_joint') else 0,'extra_damping_nm_s_rad':0}:
            raise ValueError("changed effective delay")
    factory=dyn.load_model(cfg['urdf'])
    base=variant(factory,cfg['support'],'both',cfg['gravity_scale'])
    if dyn.model_fingerprint(base)!=cfg['plant_fingerprint']:
        raise ValueError('SR7 plant mismatch')
    return base,xml_template(base,cfg),cfg,study


def model(base,template,added_j,added_b,all_hips=False):
    if not (0<=added_j<=1 and 0<=added_b<=12):
        raise ValueError('outside the offline study range')
    if added_j==added_b==0:
        return base
    root=ET.fromstring(template)
    mass=base.model.dof_armature.copy()
    drag=base.model.dof_damping.copy()
    for i in HIPS if all_hips else REAR:
        name=dyn.JOINTS[i]
        vi=base.model.joint(name).dofadr[0]
        node=root.find(f".//worldbody//joint[@name='{name}']")
        if added_j:
            mass[vi]+=added_j
            node.set('armature',str(mass[vi]))
        if added_b:
            drag[vi]+=added_b
            node.set('damping',str(drag[vi]))
    spec=ET.tostring(root,encoding='unicode')
    m=MJ.MjModel.from_xml_string(spec)
    if not (np.array_equal(m.dof_armature,mass) and np.array_equal(m.dof_damping,drag)):
        raise ValueError("wrong joint parameters")
    for name in ('body_mass','body_inertia','geom_size','geom_pos','geom_quat','geom_friction',
                 'dof_frictionloss','dof_solref','dof_solimp','actuator_gear','jnt_axis','jnt_range'):
        if not np.array_equal(getattr(m,name),getattr(base.model,name)):
            raise ValueError(name)
    return replace(base,model=m,sources=dict(base.sources,
              generated_mjcf_sha256=hashlib.sha256(spec.encode()).hexdigest()))


def sample(sim, times, field, axes):
    x=sim['t_ns']-sim['t_ns'][0]
    t=times-sim['t_ns'][0]
    if t[0]<0 or t[-1]>x[-1]:
        raise ValueError("extrapolation")
    return np.column_stack([np.interp(t,x,sim[field][:,i]) for i in axes])


def history(w,inputs):
    hist=dyn.inputs(dict(w,t0_ns=inputs[0],t1_ns=inputs[1]),history_ns=4*MS)
    off=hist[7]
    check_heart(w['raw_target'][off:off+len(hist[3]),:,6])
    np.testing.assert_array_equal(hist[4][-len(inputs[4]):],inputs[4])
    return hist


def get_calibration(source):
    base,spec,cfg,study=prepare(source)
    meta,w=native(source,'A')
    if meta['native_sha256']!=study['inputs']['A']:
        raise ValueError("different A recording")
    at=study['windows']['A0']['release']
    if at>=meta['anchors'][0] or at!=int(w['raw_target_send_ns'][7293]):
        raise ValueError("wrong A0")
    end=at+200*MS-1
    require_damping(w['raw_target_send_ns'],w['raw_target'],at,end)
    inputs,proof=windows_checked(meta,w,dict(release=at,stop=end),restart=True)
    hist=history(w,inputs)
    return base,spec,cfg,at,hist,proof


def initialize(source):
    global DATA
    DATA=get_calibration(source)


def trial(coords):
    j,b=coords
    base,spec,cfg,at,hist,_=DATA
    bot=model(base,spec,j/100,b/20)
    sim=dyn.simulate(bot,*hist[:5],parameters=cfg['effective_parameters'])
    real=hist[5]
    times=real['tj']
    data=[real[field][:,REAR] for field in ('q','dq')]
    pred=[sample(sim,times,field,REAR) for field in ('q','dq')]
    loss=fit_score(times-at,*data,*pred)
    score=[float(np.mean((u[times>=at]-v[times>=at])**2)**.5) for u,v in zip(data,pred)]
    return coords,dict(added_j=j/100,added_b=b/20,loss=loss,q_rmse=score[0],dq_rmse=score[1],
                       fingerprint=dyn.model_fingerprint(bot))


def best(rows,mode,metric='loss'):
    return min((coord for coord in rows if (mode!='inertia' or coord[1]==0)
                and (mode!='damping' or coord[0]==0)),key=lambda c:(rows[c][metric],c))


def main(source,out):
    base,spec,cfg,at,hist,proof=get_calibration(source)
    out.mkdir(parents=True,exist_ok=False)
    modes=['inertia','damping','combined']
    rows={}
    with ProcessPoolExecutor(8,initializer=initialize,initargs=(source,)) as pool:
        coarse=[(j,b) for j in range(0,101,10) for b in range(0,241,10)]
        rows.update(pool.map(trial,coarse,chunksize=4))
        fine=set()
        for mode in modes:
            j,b=best(rows,mode)
            js=range(max(0,j-10),min(100,j+10)+1) if mode!='damping' else [0]
            bs=range(max(0,b-10),min(240,b+10)+1) if mode!='inertia' else [0]
            fine.update((x,y) for x in js for y in bs)
        rows.update(pool.map(trial,sorted(fine-set(coarse)),chunksize=3))
    chosen={'baseline':rows[(0,0)]}
    for mode in modes:
        chosen[mode]=rows[best(rows,mode)]
    chosen['all_hips']=dict(added_j=chosen['inertia']['added_j'],added_b=0,all_hips=True)
    chosen['all_hips']['fingerprint']=dyn.model_fingerprint(model(base,spec,chosen['inertia']['added_j'],0,True))
    write(out/'search.json',list(rows.values()))
    prev=source/'卸力与髋轴复验'
    frozen=dict(reference='A0',offset_ns=at,window=proof,fit_samples=int((hist[5]['tj']>=at).sum()),
           SR7_sha256=sha(prev/'离线候选.json'),study_sha256=sha(prev/'study.json'),
           search_sha256=sha(out/'search.json'),trials=len(rows),profiles=chosen,
           fit_code={p.name:sha(p) for p in [Path(__file__),HERE/'metrics.py']},
           record_sha256=read(source/'输入/A.json')['native_sha256'])
    write(out/'frozen.json',frozen)
    for k,x in chosen.items():
        print(k,{j:round(x[j],6) for j in ('added_j','added_b','q_rmse','dq_rmse','loss') if j in x},flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
