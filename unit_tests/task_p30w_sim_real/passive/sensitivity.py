"""SR7b split the dry resistance and solver sensitivity. Process-local models only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from dataclasses import replace
import hashlib
import sys
import xml.etree.ElementTree as ET
import numpy as np
import experiment as exp
from experiment import read, write, sha, dyn, MJ

REFERENCE=exp.build
THIGH=[i for i,n in enumerate(dyn.JOINTS) if n.endswith('_thigh_joint')]
SUFFIXES={'imp':'imp','ref':'ref','thigh':'thigh','both':'both',
          'support_half':'support','firm_half':'firm','both_half':'both'}


def variant(factory,cfg,kind,level):
    base=SUFFIXES[kind]
    if base in ('support','firm'):
        return REFERENCE(factory,cfg,base,level['calf'])
    ref=REFERENCE(factory,cfg,'support',level['calf'])
    src=Path(factory.sources['urdf'])
    xml=dyn.model_xml(ET.parse(src).getroot(),src.with_suffix('.xml'),src.with_name('scene.xml'))
    root=ET.fromstring(xml)
    root.find(".//worldbody//geom[@name='base_link_0']").set('euler',f"0 {-cfg['pitch_rad']} 0")
    selected={'both':exp.CALF+THIGH,'thigh':THIGH,'imp':exp.CALF,'ref':exp.CALF}[base]
    m=ref.model
    dry=m.dof_frictionloss.copy()
    imp=m.dof_solimp.copy()
    sr=m.dof_solref.copy()
    for i in selected:
        n=dyn.JOINTS[i]
        joint=root.find(f".//worldbody//joint[@name='{n}']")
        vi=m.joint(n).dofadr[0]
        dry[vi]=level['calf' if i in exp.CALF else 'thigh']
        joint.set('frictionloss',str(dry[vi]))
        if base!='ref':
            joint.set('solimpfriction','0.999 0.999 0.001 0.5 2')
            imp[vi]=[.999,.999,.001,.5,2]
        if base!='imp':
            joint.set('solreffriction','0.002 1')
            sr[vi]=[.002,1]
    spec=ET.tostring(root,encoding='unicode')
    alt=MJ.MjModel.from_xml_string(spec)
    for key,a in {'dof_frictionloss':dry,'dof_solimp':imp,'dof_solref':sr}.items():
        np.testing.assert_array_equal(a,getattr(alt,key))
    for key in ('geom_quat','geom_pos','geom_size','body_inertia','body_mass','dof_armature',
                'jnt_axis','jnt_range','actuator_gear','geom_friction','dof_damping'):
        np.testing.assert_array_equal(getattr(m,key),getattr(alt,key))
    return replace(factory,model=alt,sources=dict(factory.sources,
                   generated_mjcf_sha256=hashlib.sha256(spec.encode()).hexdigest()))


def extend(job):
    source,dest,case,kind,cfg,level,windows=job
    dt=250000 if kind.endswith('_half') else 500000
    with patch.object(exp,'build',variant),patch.object(dyn,'STEP_NS',dt):
        result=exp.record(*job)
    old=read(dest.parent/f'{case}-support.json')
    if (result['window']['command_sha256']!=old['window']['command_sha256'] or
            result['input_sha256']!=old['input_sha256'] or result['anchor_ns']!=old['anchor_ns']):
        raise ValueError("inputs differ from baseline")
    return case,kind,sha(dest/f'{case}-{kind}.json')


def main(source,root):
    index=read(root/'index.json')
    if sha(root/'study.json')!=index['study_sha256']:
        raise ValueError('wrong SR7 input')
    study=read(root/'study.json')
    for k,digest in study['code'].items():
        file=Path(__file__).parent/k
        if file.exists() and sha(file)!=digest:
            raise ValueError(k)
    cfg=study['frozen_support']
    windows=study['windows']
    meta,w=exp.native(source,'A')
    first=windows['A0']
    data,_=exp.windows_checked(meta,w,first)
    # Same gravity-load estimator on a second group of four joints.
    with patch.object(exp,'CALF',THIGH):
        stat=exp.static_reference(dyn.load_model(meta['urdf']),data[5],first['release'])
        stat['thigh_bias_median_nm']=stat.pop('calf_bias_median_nm')
    level=dict(calf=study['static']['reference_nm'],thigh=stat['reference_nm'])
    out=root/'约束灵敏度'
    out.mkdir(exist_ok=False)
    tasks=[(source,out,name,p,cfg,level,windows) for name in index['table'] if not name.endswith('-local')
           for p in (SUFFIXES if name in (*windows,'C') else ('both','both_half'))]
    summary=dict(source=sha(root/'index.json'),code=sha(Path(__file__)),static=stat,levels=level,table={})
    with ProcessPoolExecutor(max_workers=7) as pool:
        for case,kind,digest in pool.map(extend,tasks):
            summary['table'].setdefault(case,{})[kind]=digest
    write(out/'index.json',summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
