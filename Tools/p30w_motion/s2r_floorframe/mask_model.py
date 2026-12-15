"""Replay-only geometry adapters. Keep policy order and native qpos order separate."""
from xml.etree import ElementTree
import mujoco as mj
import numpy as np
from s2r_transfer import sessions
from s2r_hipphase.frame_delay import ROOT,require,sha,read
from s2r_contactbias.source import HERE as PREV
from .mask_live import cast,origin,GROUP,C,S

HOME=ROOT/'unit_tests/task_p30w_s2r_floorframe/mask'
PARENT='3b5bcfa7f91c0ee5fddcd83eb475b1bbbca06b1d849880a23e36db058b6ef5e9'
XML='151dfff522482900886671c23964d4d6af6d7ad8801845764d246a7d2ea14bfb'
MESH={
    'FL_CALF.STL':'3a4dc68b940289942e35f59c168ee713ab6c3972840cd9e2ae84c9d0cafa9a09',
    'FL_HIP.STL':'f888618a9ddfbe936005f0381c4b8659e42f04eb8d1898744e4a044bcaa6d003',
    'FL_THIGH.STL':'5a5d55f293d458156d59bbd280201b4c381de8213c3de60ff6ecb59ccf5bee91',
    'FL_WHEEL.STL':'e6156008a49d8e97243cebb0a52be1c824f34f43f524b4e92a70c4399ea0cb2c',
    'RL_HIP.STL':'45c7cd4e3470d507a9fb350cbd4387d454129b98eeee7f8c69319ea2d0540054',
    'TRUNK.STL':'7449b4a775c05e52fb1281eb82a0df8e31bdeaeaf1866c1f0c75b0ce2fa6ca38'}

def parent():
    path=PREV.parent/'SHA256SUMS'
    require(sha(path)==PARENT,'prior version')
    files={k:v for v,k in (line.split('  ',1) for line in path.read_text().splitlines())}
    result=[]
    for name in ('工况.csv','制动.csv'):
        f=PREV/'低障'/name
        require(sha(f)==files[str(f.relative_to(ROOT))],'prior '+name)
        result.append(read(f))
    require(tuple(map(len,result))==(68,34),'coverage')
    return result

def factory():
    urdf=sessions.URDF
    xml=urdf.with_suffix('.xml')
    require(sha(urdf)==sessions.SHA and sha(xml)==XML,'device')
    paths={urdf.parent/e.get('filename') for e in ElementTree.parse(urdf).findall('.//visual/geometry/mesh')}
    require({p.name:sha(p) for p in paths}==MESH,'mesh revisions')
    m=mj.MjModel.from_xml_path(str(xml))
    require(m.nq==23 and m.ngeom==34 and (m.geom_group==0).sum()==17,'factory')
    # In this separate optical-only model select just the 17 factory visual geoms.
    # Reuse the identical batched ray code without changing the live group filter.
    m.geom_group[:]=np.where(m.geom_group==0,3,0)
    return m

def shift_joints(q,source,target):
    require(q.shape==source.shape==target.shape==(23,) and np.isfinite(q+source+target).all(),'qpos')
    out=q.copy()
    out[7:]=q[7:]-source[7:]+target[7:]
    return out

def recover(raw,qi):
    require(raw.shape==(46,) and np.isfinite(raw).all() and abs(np.linalg.norm(raw[3:7])-1)<1e-5,'state')
    require(np.array_equal(np.sort(qi),np.arange(7,23)),'joint permutation')
    q=raw[:23].copy()
    q[qi]=raw[13:29]
    return q

def ray_class(name):
    if name=='base_link':return 'trunk'
    if name.endswith('_foot'):return 'wheel'
    if name.endswith(('_hip','_thigh','_calf')):return 'leg'
    raise ValueError('not robot')

class Body:
    def __init__(self,m):
        self.m=m
        self.d=mj.MjData(m)
        self.parts={i:m.body(m.geom_bodyid[i]).name for i in range(m.ngeom) if m.geom_group[i]==3}
        self.labels={i:ray_class(name) for i,name in self.parts.items()}

    def set(self,q):
        self.d.qpos[:]=q
        mj.mj_fwdPosition(self.m,self.d)

    def align(self,other):
        self.set(shift_joints(other.d.qpos,other.m.qpos0,self.m.qpos0))
        error=max(float(np.max(abs(getattr(self.d,k)[1:]-getattr(other.d,k)[1:]))) for k in ['xpos','xmat'])
        require(error<1e-9,'kinematic registration')
        return error

    def intersect(self,pose,z,mount):
        distances,ids=cast(self.m,self.d,pose,z,mount)
        require(set(np.unique(ids))<=set(self.parts)|{-1},'unexpected geometry')
        return distances,ids

    def scalar(self,pose,z,mount):
        x,y,h=origin(pose,mount)
        point=np.array([x,y,z])
        co,si=np.cos(h),np.sin(h)
        vec=np.c_[C*co-S*si,S*co+C*si,np.zeros(360)]
        gid=np.empty(1,np.int32)
        return np.array([mj.mj_ray(self.m,self.d,point,v,GROUP,False,-1,gid) for v in vec])
