"""Post hoc check of joint-induced motion under idealized no-slip wheel constraints."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from .optic_extract import read,table,verify,require,dump,f,PRIOR,offline,old
from .optic_score import WHEELS

ROBOT=f.LAB/'P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf'
URDF='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
NAMES=[a[:2]+'_'+b+'_joint' for a in WHEELS for b in ('hip','thigh','calf','foot')]


def geometry():
    require(f.digest(ROBOT)==URDF,'device')
    tree=ET.parse(ROBOT)
    params=[]
    for wheel in WHEELS:
        k=wheel[:2]
        coll=tree.find("link[@name='"+k+"_foot']/collision")
        radius=float(coll.find('geometry/cylinder').get('radius'))
        offset=float(coll.find('origin').get('xyz').split()[1])
        h,t,c,w=[tree.find("joint[@name='"+k+'_'+s+"_joint']") for s in ('hip','thigh','calf','foot')]
        for j in (h,t,c,w):
            require(j.find('axis').get('xyz')==('1 0 0' if j==h else '0 1 0'),'axis')
            require(list(map(float,j.find('origin').get('rpy').split()))==[0,0,0],'origin')
        x,y,_=map(float,h.find('origin').get('xyz').split())
        a=float(t.find('origin').get('xyz').split()[1])+offset
        l,r=[-float(j.find('origin').get('xyz').split()[2]) for j in (c,w)]
        params.append([x,y,a,l,r,radius])
    return np.array(params).T


def invert(p,v):
    r=p-p.mean(axis=1,keepdims=True)
    den=(r*r).sum(axis=(1,2))
    require((den>1e-8).all(),'singular support')
    return ((r[:,:,1]*v[:,:,0]-r[:,:,0]*v[:,:,1]).sum(axis=1)/den)


def patch(q,params):
    x,y,a,l,r,rad=params
    h,u,c,w=np.moveaxis(q.reshape(len(q),4,4),-1,0)
    z=u+c
    px=x-l*np.sin(u)-r*np.sin(z)
    py=y+a*np.cos(h)+(l*np.cos(u)+r*np.cos(z)+rad)*np.sin(h)
    points=np.stack([px,py],axis=-1)
    legs=np.diff(points,axis=0)
    legs[:,:,0]-=rad*np.diff(z,axis=0)
    wheels=np.zeros_like(legs)
    wheels[:,:,0]=-rad*.5*(w[:-1]+w[1:])
    return .5*(points[:-1]+points[1:]),legs,wheels


def solve(t,q,params,a,b):
    i=int(t.searchsorted(a,'right'))-1
    j=int(t.searchsorted(b))
    require(i>=0 and i<j<len(t) and (np.diff(t[i:j+1])<=20000000).all(),'coverage')
    tick=t[i:j+1]
    value=q[i:j+1].copy()
    times=np.concatenate(([a],tick[1:-1],[b]))
    value[0]=q[i]+(a-t[i])/(t[i+1]-t[i])*(q[i+1]-q[i])
    value[-1]=q[j-1]+(b-t[j-1])/(t[j]-t[j-1])*(q[j]-q[j-1])
    dt=np.diff(times)*1.e-9
    require((dt>0).all() and np.isfinite(value).all(),'clock')
    p,leg,rate=patch(value,params)
    wheel=rate*dt[:,None,None]
    total=leg+wheel
    full=invert(p,total)
    vel=np.stack([-p[:,:,1],p[:,:,0]],axis=-1)*full[:,None,None]+total
    motion=vel.mean(axis=1)
    resid=vel-motion[:,None,:]
    mismatch=np.linalg.norm(resid.sum(axis=0),axis=1)
    roll=wheel[:,:,0].sum(0)*1e3
    return dict(yaw=np.rad2deg(full.sum()),leg=np.rad2deg(invert(p,leg).sum()),
         spin=np.rad2deg(invert(p,wheel).sum()),max_mis_mm=mismatch.max()*1e3,
         x_mm=-1e3*motion[:,0].sum(),y_mm=-1e3*motion[:,1].sum(),
         **{w[:2]+'_mm':x for w,x in zip(WHEELS,roll)},
         **{'drop_'+w[:2]:np.rad2deg(invert(np.delete(p,k,axis=1),np.delete(total,k,axis=1)).sum())
         for k,w in enumerate(WHEELS)})


def signals(batch):
    with np.load(f.RAW/'主操作段_原频率.npz') as raw:
        require(list(raw['joint_names'])==NAMES,'feedback')
        state=raw['state']
        q=state[:,:,0].copy()
        q[:,3::4]=state[:,3::4,1]
        data={'real':(raw['state_board_ns'],q,raw['target_board_ns'],raw['target'][:,3::4,1])}
    for name in old.MODELS:
        with np.load(PRIOR.parent.parent/'原厂策略闭环/步态分解01/闭环'/(batch+'_'+name+'.npz')) as sim:
            require(list(sim['joint_names'])==NAMES,'order')
            keys=[list(sim['axis_names']).index(k) for k in WHEELS]
            data[name]=(sim['board'],sim['predict'],sim['tick_ns'],sim['sim_mit'][:,keys,1])
    return data


def main(out,dest):
    verify(out)
    old.references(PRIOR,True)
    params=geometry()
    rows=[]
    for batch in ('D1','D2'):
        data=signals(batch)
        group=read(out/batch/'逐侧.csv')
        for r in group:
            if not (r['phase']=='tail' or r['phase'].startswith('after') or r['phase']=='decel'):continue
            a,b=int(r['t0']),int(r['t1'])
            for name,(t,q,u,w) in data.items():
                i=u.searchsorted(a,'right')-1
                j=u.searchsorted(b)
                require(i>=0 and j<len(u) and np.diff(u[i:j+1]).max()<=10000000,'target interval')
                pred=solve(t,q,params,a,b)
                y=float(r['imu' if name=='real' else name])
                rows.append(dict(batch=batch,event=r['event'],camera=r['camera'],phase=r['phase'],
                  source=name,i=r['i'],j=r['j'],t0=a,t1=b,visual=r['angle'],body=y,
                  peak_target=float(abs(w[i:j]).max()),**pred))
    means=[]
    for e in ('1','2','3','4'):
        for name in ('real','sr9','selected'):
            tail=[r for r in rows if r['phase']=='tail' and r['event']==e and r['source']==name]
            a,b=tail
            rec=dict(event=e,source=name,peak_target=max(x['peak_target'] for x in tail))
            rec.update({k:(float(a[k])+float(b[k]))/2 for k in ['visual','body',*pred]})
            means.append(rec)
            print(e,name,*[round(rec[k],3) for k in ('visual','body','yaw','leg','spin','peak_target','max_mis_mm','drop_FL','drop_RL','drop_FR','drop_RR')])
    dest.mkdir()
    table(dest/'逐侧.csv',rows)
    table(dest/'余转.csv',means)
    dump(dest/'几何.json',dict(urdf=URDF,geometry=params.tolist(),keys=NAMES,
        prior=f.digest(out/'冻结.json'),code=f.digest(Path(__file__)),
        phases=[f.digest(out/s/'逐侧.csv') for s in ('D1','D2')]))


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]),Path(sys.argv[2]))
