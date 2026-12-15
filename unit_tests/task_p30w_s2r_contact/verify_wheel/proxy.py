"""Check the relative force estimate from virtual work, with the common model bias canceled."""
from check import *
import xml.etree.ElementTree as ET

def proxy(d,zero):
    q=d['state'][:,:,0].reshape(-1,4,4)
    dq=d['state'][:,:,1].reshape(-1,4,4)
    h,a,b=q[:,:,0]-zero,q[:,:,1],q[:,:,2]
    lat=np.array([1.,1.,-1.,-1.])
    ii=d['tu'].searchsorted(d['t'],'right')-1
    vertical=Rotation.from_quat(d['imu'][ii,6:]).as_matrix()[:,2]@d['R'].T
    axis=np.stack([np.zeros_like(h),np.cos(h),np.sin(h)],axis=2)
    axial=np.sum(axis*vertical[:,None],axis=2,keepdims=True)
    radial=vertical[:,None]-axial*axis
    radial/=np.linalg.norm(radial,axis=2,keepdims=True)
    def down(q):
        return np.stack([-.32*np.sin(q),.32*np.cos(q)*np.sin(h),-.32*np.cos(q)*np.cos(h)],axis=2)
    calf=down(a+b)+.06*lat[None,:,None]*axis-.108*radial
    thigh=calf+down(a)
    hip=thigh+.15279*lat[None,:,None]*axis
    jt=np.stack([np.cross([1.,0.,0.],hip),np.cross(axis,thigh),np.cross(axis,calf)],axis=2)
    ci=d['tc'].searchsorted(d['t'],'right')-1
    p,v,ff,kp,kd,cap=np.moveaxis(d['u'][ci].reshape(-1,4,4,6),-1,0)
    tau=np.clip(ff+kp*(p-q)+kd*(v-dq),-cap,cap)
    actual=d['state'][:,:,2].reshape(-1,4,4)
    reaction=np.linalg.solve(jt,(tau-actual)[:,:,:3,None])[...,0]
    dz=np.sum(reaction*vertical[:,None],axis=-1)
    delta=dz-(d['balance']-d['command'])
    return np.max(abs(delta)),int(np.sum(d['hu'][ii]>d['hs'])),int(np.sum(d['hc'][ci]>d['hs']))

def main0(root,raw,old,urdf):
    meta=load(root/'转向输入/inputs.json')
    assert sha(urdf)==meta['urdf']
    xml=ET.parse(urdf)
    for j,n in enumerate(LEGS):
        w=xml.find(f".//link[@name='{n}_foot']")
        assert float(w.find('inertial/inertia').attrib['iyy'])==.0089754
        geom=w.find('collision/geometry/cylinder')
        assert float(geom.attrib['radius'])==.108 and float(geom.attrib['length'])==.045
        side=1 if j<2 else -1
        fore=(-1)**j
        for k,pos in enumerate([[fore*.3015,side*.067,0],[0,side*.15279,0],[0,0,-.32],[0,0,-.32]]):
            joint=xml.find(f".//joint[@name='{JOINTS[4*j+k]}']")
            near(np.fromstring(joint.find('origin').attrib['xyz'],sep=' '),pos)
            near(np.fromstring(joint.find('axis').attrib['xyz'],sep=' '),[1,0,0] if k==0 else [0,1,0])
    d=sources(root,raw,old)
    zero=load(old.parent/'支撑与响应复验/补充/fixed.json')['profiles']['ref_j']['hip_ref_rad']
    for name,z in d.items():
        err,imu,mit=proxy(z,zero)
        print('proxy',name,err,imu,mit)
        assert err<1e-8
    data=load(raw)
    ref=root.parent/'轮地复核01'
    static=load(ref/'static.json')['first']['windows']
    assert len(static)==6
    summary=load(ref/'static_frozen.json')
    assert static[0]['start']==summary['first_start'] and static[-1]['end']==summary['first_end']
    for win in static:
        t=data['imu_board_ns']
        imu=data['imu'][(t>=win['start'])&(t<win['end'])]
        up=Rotation.from_quat(imu[:,6:]).as_matrix()[:,2].mean(0)
        near(up/np.linalg.norm(up),win['u'])
    u=np.mean([r['u'] for r in static],axis=0);n=np.mean([r['n'] for r in static],axis=0)
    near(np.asarray(summary['R'])@(u/np.linalg.norm(u)),n/np.linalg.norm(n))
    print('6 static windows and reference verified')

if __name__=='__main__':main0(*map(Path,sys.argv[1:]))

def packet_timing(base):
    for file in sorted((base/'转向输入').glob('*.npz')):
        d=load(file)
        board=d['tc'].searchsorted(d['t'],'right')-1
        arr=np.minimum(board,d['hc'].searchsorted(d['hs'],'right')-1)
        late=arr!=board
        x=d['u'][board]
        y=d['u'][arr]
        count=lambda cond:int(np.sum(cond))
        print(file.stem,'board vs arrival',count(late),'changed all',count((x!=y).any((1,2))),
              'changed wheel',count((x[:,W]!=y[:,W]).any((1,2))),
              'max delay ms',round(max(0,(d['hc'][board]-d['hs']).max()/MS),6))

if __name__=='__main__':packet_timing(Path(sys.argv[1]))
