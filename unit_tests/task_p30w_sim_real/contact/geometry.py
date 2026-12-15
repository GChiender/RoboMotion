"""SR9. Infer equivalent radii OR hip reference offsets entirely on A0."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from unittest.mock import patch
import numpy as np
from support_gap import corrections, stationary, MS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hip'))
from verify import fixed
from fit import MJ, dyn, HIPS, REAR, model, sha, read, write, native, windows_checked
from experiment import quaternion_at, LEG

LIMBS=['FL','RL','FR','RR']
PREV='后髋惯量与阻尼对照'
TAGS=['sr8','shared','rear','ref_rear','all','ref_all','rear_half','all_j','all_j_half']


def bundle(source):
    prev=source/PREV
    index=read(prev/'index.json')
    if (sha(prev/'index.json')!=read(prev/'导出索引.json')['source_sha256']
            or sha(prev/'frozen.json')!=index['frozen_sha256']
            or sha(HERE.parent/'hip'/'verify.py')!=index['code_sha256']):
        raise ValueError('SR8 archive changed')
    base,spec,cfg,study,p=fixed(source,prev)
    j=p['inertia']['added_j']
    robot=model(base,spec,j,0)
    root=ET.fromstring(spec)
    for i in REAR:
        n=dyn.JOINTS[i]
        node=root.find(f".//worldbody//joint[@name='{n}']")
        node.set('armature',str(base.model.dof_armature[base.model.joint(n).dofadr[0]]+j))
    spec=ET.tostring(root,encoding='unicode')
    if (dyn.model_fingerprint(robot)!=p['inertia']['fingerprint']
            or hashlib.sha256(spec.encode()).hexdigest()!=robot.sources['generated_mjcf_sha256']):
        raise ValueError('SR8 XML drift')
    return robot,spec,cfg,study,p,index


def build(robot,spec,p,profile):
    if profile['kind']=='sr8':
        return robot
    root=ET.fromstring(spec)
    ref=robot.model
    mass=ref.dof_armature.copy()
    zeros=ref.qpos0.copy()
    size=ref.geom_size.copy()
    for limb,bias,dr in zip(LIMBS,profile['hip_ref_rad'],profile['radius_delta_m']):
        joint=limb+'_hip_joint'
        body=limb+'_thigh_1'
        xml=root.find(f".//worldbody//joint[@name='{joint}']")
        if bias:
            zeros[ref.joint(joint).qposadr[0]]=bias
            xml.set('ref',str(bias))
        if dr:
            g=ref.geom(body).id
            size[g,0]+=dr
            node=root.find(f".//worldbody//geom[@name='{body}']")
            node.set('size',f'{size[g,0]} {size[g,1]}')
        if limb.startswith('F') and profile['front_inertia']:
            vi=ref.joint(joint).dofadr[0]
            mass[vi]+=p['inertia']['added_j']
            xml.set('armature',str(mass[vi]))
    text=ET.tostring(root,encoding='unicode')
    m=MJ.MjModel.from_xml_string(text)
    for arr,expected in [(m.geom_size,size),(m.qpos0,zeros),(m.dof_armature,mass)]:
        np.testing.assert_array_equal(arr,expected)
    for attr in ('body_mass','body_inertia','body_ipos','body_quat','body_pos','jnt_axis','jnt_range',
                 'dof_frictionloss','dof_damping','actuator_gear','geom_pos','geom_quat','geom_friction'):
        np.testing.assert_array_equal(getattr(m,attr),getattr(ref,attr))
    return replace(robot,model=m,sources=dict(robot.sources,
                 generated_mjcf_sha256=hashlib.sha256(text.encode()).hexdigest()))


class Support:
    def __init__(self,m):
        self.m=m
        self.d=MJ.MjData(m)
        self.qi=m.jnt_qposadr[[m.joint(n).id for n in dyn.JOINTS]]
        self.thigh=[m.geom(n+'_thigh_1').id for n in LIMBS]
        self.wheel=[m.geom(n+'_foot_0').id for n in LIMBS]
        self.belly=m.geom('base_link_0').id
        if not (np.all(m.geom_type[self.thigh+self.wheel]==MJ.mjtGeom.mjGEOM_CYLINDER)
                and m.geom_type[self.belly]==MJ.mjtGeom.mjGEOM_BOX):
            raise ValueError('wrong shape')
        self.d.qpos[:3]=0.

    def heights(self,q,quat):
        m,d=self.m,self.d
        d.qpos[3:7]=quat[[3,0,1,2]]/np.linalg.norm(quat)
        d.qpos[self.qi]=q
        MJ.mj_kinematics(m,d)
        b=self.belly
        g=self.thigh+self.wheel
        z=d.geom_xmat[:,6:]
        belly=d.geom_xpos[b,2]-abs(z[b])@m.geom_size[b]
        projection=np.linalg.norm(z[g,:2],axis=1)
        clearance=d.geom_xpos[g,2]-projection*m.geom_size[g,0]-abs(z[g,2])*m.geom_size[g,1]-belly
        return clearance[:4],projection[:4],clearance[4:]

    def refs(self,q,quat):
        # In MuJoCo the physical angle is qpos-ref. Only each limb's own hip
        # affects its clearance relative to the same fixed trunk.
        def gaps(x):
            y=q.copy()
            y[HIPS]-=x
            return self.heights(y,quat)[0]
        lo=np.full(4,-.12)
        hi=-lo
        sign=np.sign(gaps(lo))
        if np.any(sign*gaps(hi)>=0):
            raise ValueError('not bracketed')
        for _ in range(25):
            mid=(lo+hi)/2
            same=gaps(mid)*sign>=0
            lo,hi=np.where(same,mid,lo),np.where(same,hi,mid)
        if np.max(abs(gaps(mid)))>1e-7:
            raise ValueError('unresolved')
        return mid


def aligned(real,anchor):
    tj=real['tj']-anchor
    ti=real['tu']-anchor
    good=(tj>=ti[0])&(tj<=ti[-1])
    q=real['imu'][:,6:10]
    quat=quaternion_at(ti,q/np.linalg.norm(q,axis=1,keepdims=True),tj[good])
    return tj[good],real['q'][good],real['dq'][good][:,LEG],quat


def main(source,out):
    robot,spec,cfg,study,p,index=bundle(source)
    w0=study['windows']['A0']
    a=w0['release']
    meta,w=native(source,'A')
    if meta['native_sha256']!=study['inputs']['A'] or a>=meta['anchors'][0]:
        raise ValueError('not A0')
    inputs,proof=windows_checked(meta,w,w0)
    real=inputs[5]
    static=stationary(real['tj']-a,real['dq'][:,LEG])
    t,q,vel,quat=aligned(real,a)
    mask=(t>=800*MS)&(t<1200*MS)
    if t[mask][0]>804*MS or t[mask][-1]<1193*MS:
        raise ValueError('insufficient common support')
    support=Support(robot.model)
    heights,proj,_=map(np.array,zip(*(support.heights(x,y) for x,y in zip(q[mask],quat[mask]))))
    dr=corrections(heights,proj)
    ref=np.median([support.refs(x,y) for x,y in zip(q[mask],quat[mask])],axis=0)
    configs={}
    for name in TAGS:
        kind=name.removesuffix('_half')
        selected=np.array([kind in ('all','all_j','ref_all') or limb.startswith('R') for limb in LIMBS])
        r=np.zeros(4)
        b=np.zeros(4)
        if kind=='shared':
            r[selected]=np.mean(dr[selected])
        elif kind.startswith('ref_'):
            b[selected]=ref[selected]
        elif kind!='sr8':
            r[selected]=dr[selected]
        profile=dict(kind=name,radius_delta_m=r.tolist(),hip_ref_rad=b.tolist(),
                     front_inertia=kind=='all_j',step_ns=250000 if name.endswith('_half') else 500000)
        test=build(robot,spec,p,profile)
        with patch.object(dyn,'STEP_NS',profile['step_ns']):
            profile.update(fingerprint=dyn.model_fingerprint(test))
        check=Support(test.model)
        residual=np.median([check.heights(x,y)[0] for x,y in zip(q[mask],quat[mask])],axis=0)
        profile['A0_clearance_mm']=(residual*1e3).tolist()
        if kind not in ['sr8','shared'] and np.max(abs(residual[selected]))>1e-5:
            raise ValueError('contact residuals')
        configs[name]=profile
        print(name,np.round(residual*1000,4))
    frozen=dict(source='A0',release_ns=a,record_sha256=meta['native_sha256'],command_sha256=proof['command_sha256'],
            order=LIMBS,interval_ms=[800,1200],samples=int(mask.sum()),state_samples=int(static.sum()),
            offsets_ns=[int(t[mask][0]),int(t[mask][-1])],max_abs_leg_speed=float(abs(vel[mask]).max()),
            clearance_mm_percentiles_5_50_95=(np.percentile(heights,[5,50,95],axis=0)*1e3).tolist(),
            radius_delta_m=dr.tolist(),hip_ref_rad=ref.tolist(),profiles=configs,
            previous_index_sha256=sha(source/PREV/'index.json'),
            code={n:sha(HERE/n) for n in ['geometry.py','support_gap.py']})
    out.mkdir(exist_ok=False)
    write(out/'fixed.json',frozen)
    print('dR mm',dr*1000,'ref rad',ref, 'N',int(mask.sum()))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
