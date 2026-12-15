"""Local counterfactual geometry. No state is advanced. No command API."""
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from s2r_interleave.repeat_sim import Room,check,write,digest,marker
from .rear import mean2,mean4
from .rear_source import archives,HERE

def perturb(q,axis,amount):
    q=np.array(q,dtype=float,copy=True)
    if q.ndim!=2 or q.shape[1]!=7 or not (np.isfinite(q).all() and np.isfinite(amount)
       and np.all(np.abs((q[:,3:]**2).sum(axis=1)-1)<1e-6)):
        raise ValueError('invalid position')
    if axis=='yaw':
        # Left-multiply each camera body quaternion by a world-up rotation.
        angle=np.radians(amount)*.5
        c,s=np.cos(angle),np.sin(angle)
        w,x,y,z=q[:,3:].T
        q[:,3:]=np.stack([c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w],axis=1)
    elif axis in ('x','y','z'):
        q[:,'xyz'.index(axis)]+=amount/1000
    else:raise ValueError('axis')
    return q

def longest(values):
    return max(len(list(g)) for _,g in groupby(values))

def variants(q):
    yield 'archive',0,q
    for mode in ('position_fixed','orientation_fixed','both_fixed'):
        new=q.copy()
        if mode!='orientation_fixed':new[:,:3]=q[0,:3]
        if mode!='position_fixed':new[:,3:]=q[0,3:]
        yield mode,0,new
    for axis in ('x','y','z','yaw'):
        for amount in ([-.25,-.05,.05,.25] if axis=='yaw' else [-5,-1,1,5]):
            yield axis,amount,perturb(q,axis,amount)

def run(dest):
    records,ex,_,_,scene,cfg,*_=archives()
    slot=(ex[:,2]==1)&(ex[:,0]>=245)&(ex[:,0]<=250)
    clip=ex[slot]
    check(len(clip)==6 and all(marker(cfg,i) is None for i in clip[:,3]),'window')
    room=Room(scene)
    table=[]
    for axis,amount,q in variants(clip[:,6:]):
        for scale,render in [(1,Room.frame),(2,mean2),(4,mean4)]:
            im=[render(room,v,1,None) for v in q]
            keys=[sha256(x).hexdigest() for x in im]
            changes=[int(np.any(a!=b,axis=2).sum()) for a,b in zip(im,im[1:])]
            n=longest(keys)
            table.append(dict(axis=axis,delta=amount,scale=scale,changed=sum(x>0 for x in changes),
                distinct=len(set(keys)),longest=n,at_least_three=int(n>=3),same_six=int(n==6),
                **{f'changed_at_{i+245}':x for i,x in enumerate(changes)}))
    write(dest/'位姿扰动.csv',table)
    for scale in (1,2,4):
        v=[x for x in table if x['scale']==scale and x['delta']]
        print('scale',scale,'six',sum(x['same_six'] for x in v),'triple',
              sum(x['at_least_three'] for x in v),'total',len(v))

if __name__=='__main__':
    if sys.argv[1]=='verify':
        with TemporaryDirectory() as d:
            run(Path(d))
            check(digest(Path(d)/'位姿扰动.csv')==digest(HERE/'正式/位姿扰动.csv'),'sensitivity')
        print('MATCH sensitivity CSV')
    else:run(Path(sys.argv[1]))
