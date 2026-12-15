"""Alternative geometry using explicitly rotated tire material and planar least squares."""
import sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import interp1d
from .optic_leg import geometry,signals,ROBOT
from .optic_extract import read,table,offline,require,f as origin


def comp(stamp,q,a,b):
    tree=ET.parse(ROBOT)
    tt=np.r_[a,stamp[(stamp>a)&(stamp<b)],b]
    y=interp1d(stamp-a,q,axis=0)(tt-a)
    n=len(tt)-1
    before=[];later=[]
    for key,k in zip(('FL','RL','FR','RR'),range(4)):
        rot=Rotation.identity(n+1)
        position=np.zeros((n+1,3))
        for i,part in enumerate(('hip','thigh','calf','foot')):
            joint=tree.find("joint[@name='"+key+'_'+part+"_joint']")
            position+=rot.apply(np.fromstring(joint.find('origin').get('xyz'),sep=' '))
            axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
            if i<3:rot=rot*Rotation.from_rotvec(y[:,k*4+i,None]*axis)
        coll=tree.find("link[@name='"+key+"_foot']/collision")
        center=position+rot.apply(np.fromstring(coll.find('origin').get('xyz'),sep=' '))
        radius=float(coll.find('geometry/cylinder').get('radius'))
        omega=.5*(y[:-1,k*4+3]+y[1:,k*4+3])
        bottom=rot[:n].inv().apply(np.array([0.,0.,-radius]))
        inc=Rotation.from_rotvec(axis*(np.diff(tt)*omega*1.e-9)[:,None])
        before.append((center[:-1]+rot[:n].apply(bottom))[:,:2])
        later.append((center[1:]+rot[1:].apply(inc.apply(bottom)))[:,:2])
    v=np.array(before);u=np.array(later)
    # Fit rotation of the four baseline contacts without linearizing yaw.
    v=(v-v.mean(0)).transpose((0,2,1))
    u=(u-u.mean(0)).transpose((0,2,1))
    c=((u[:,0]-1j*u[:,1])*(v[:,0]+1j*v[:,1])).sum(0)
    return np.rad2deg(np.angle(c).sum())


def main(out):
    geometry()
    checks=[]
    old=read(out/'轮腿/逐侧.csv')
    for tag in ['D1','D2']:
        inputs=signals(tag)
        raw=np.load(origin.RAW/'主操作段_原频率.npz')
        for x in read(out/'余转输入.csv'):
            if x['batch']!=tag:continue
            for name,(t,q,u,w) in inputs.items():
                a,b=map(int,(x['t0'],x['t1']))
                assert (t.searchsorted([a,b],'right')-1).tolist()==[int(x[('state' if name=='real' else name+'_board')+'_left'+k]) for k in '01']
                y,=[r for r in old if r['source']==name and r['phase']=='tail' and r['camera']==x['camera'] and r['event']==x['event']]
                fit=comp(t,q,a,b)
                d=fit-float(y['yaw'])
                peak=None
                if name=='real':
                    f=raw['target'][int(x['target_left0']):int(x['target_left1'])+1,3::4,2]
                    peak=abs(f).max()
                checks.append(dict(event=x['event'],camera=x['camera'],source=name,estimate=y['yaw'],
                                   nonlinear=fit,difference_deg=d,real_peak_wheel_ff=peak))
        raw.close()
    err=max(abs(r['difference_deg']) for r in checks)
    print(len(checks),err)
    require(len(checks)==24 and err<.1,'geometry')
    table(out/'几何复算.csv',checks)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
