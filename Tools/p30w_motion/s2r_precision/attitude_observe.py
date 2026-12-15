"""Construct equal-pose estimates, keeping historical review stops out of the fit."""
from pathlib import Path
import sys
import numpy as np
from s2r_corridor import contact_run as c
from s2r_transfer import stand as st
from s2r_rgb.contact_static import Geometry,steady,plane,fit_rot,unit,up,angle
from s2r import yaw
from .attitude import design,region,estimate,rotate

WORK=c.ROOT/'unit_tests/task_p30w_s2r_precision/attitude'
c.s.au.WORK=c.s.e.SCRATCH=c.s.policy_clock.WORK=WORK
WINDOW=200_000_000

def windows(d,name,g,edges):
    t=d['state_board_ns']
    a,b=edges[0,0],edges[-1,1]
    lo=t[0] if name!='D2' else d['turn_command_board_ns'][1,-1]+1_600_000_000
    for k in ('imu','state','target','cmd'):
        c.require(np.all(np.diff(d[k+'_board_ns'])>0),'timestamps')
    groups=[]
    for side,left,right in [('before',lo,a),('after',b,t[-1])]:
        if name=='D1' and side=='after':continue
        runs=[]
        first=int(t[0]+((left-t[0]+WINDOW-1)//WINDOW)*WINDOW)
        for start in range(first,int(right)-WINDOW+1,WINDOW):
            end=start+WINDOW
            spans=[region(d[k+'_board_ns'],start,end,m) for k,m in zip(('imu','state','target','cmd'),(10,4,4,100))]
            if None in spans:continue
            im,state,mit,cmd=[d[k][sl] for k,sl in zip(('imu','state','target','cmd'),spans)]
            if not steady(state[:,:,1],im[:,3:6],cmd,im[:,:3]):continue
            c.require((state[:,:,5]==4096).all() and not state[:,:,6].any(),'health')
            st.check_imu(d['imu_board_ns'][spans[0]],im)
            st.check_heart(mit[:,:,6])
            q=np.median(state[:,:,0],axis=0)
            n,r=plane(*g(q))
            u=unit(up(im[:,6:]).mean(0))
            f=unit(im[:,:3].mean(0))
            y=np.degrees(yaw(im[:,6:]).mean())
            row=dict(name=name,period=side,start=start,end=end,yaw_deg=y,plane_mm=r*1000,
                imu_acc_deg=angle(u,f),gyro_peak=np.linalg.norm(im[:,3:6],axis=1).max(),
                dq_peak=abs(state[:,:,1]).max(),acc_norm=np.linalg.norm(im[:,:3].mean(0)),
                imu=len(im),joint=len(state),cmd=len(cmd),mit=len(mit))
            for key,vec in [('q',u),('a',f)]:
                _,rx,ry=fit_rot(vec,n)
                row[key+'x']=rx
                row[key+'y']=ry
            if not runs or runs[-1][-1]['end']!=start:runs.append([])
            runs[-1].append(row)
        # D has a small turn before the main turns. Keep the longest run at each heading.
        chosen=[]
        for ar in sorted(runs,key=len,reverse=True):
            if len(ar)<3:continue
            if any(abs(np.angle(np.exp(1j*np.deg2rad(ar[0]['yaw_deg']-s[0]['yaw_deg']))))<np.deg2rad(10) for s in chosen):continue
            chosen.append(ar)
        for ar in sorted(chosen,key=lambda p:p[0]['start']):
            groups.append(ar)
    return groups

def observe(inputs,names,dest):
    card,bots=st._load(st.SOURCE)
    g=Geometry(bots['ref_j'].model)
    poses=[]
    wins=[]
    for n in names:
        d,p=c.s.state.source(inputs,n)
        for j,segment in enumerate(windows(d,n,g,p['edges'])):
            row=dict(name=n,pose=n+'_'+str(j),period=segment[0]['period'],start=segment[0]['start'],
                     end=segment[-1]['end'],windows=len(segment))
            for w in segment:
                w.update(pose=row['pose'])
                wins.append(w)
            for k in ('yaw_deg','plane_mm','imu_acc_deg','qx','qy','ax','ay'):
                v=np.array([w[k]for w in segment])
                row[k]=np.mean(v) if k!='yaw_deg' else np.angle(np.exp(1j*np.deg2rad(v)).mean(),deg=True)
            poses.append(row)
    c.csv_out(dest/'静止窗.csv',wins)
    c.csv_out(dest/'姿态.csv',poses)
    return poses,card['urdf_sha256']

def params(poses):
    y=[w['yaw_deg']for w in poses]
    session=[w['name'][0]for w in poses]
    X=design(y,session)
    z=np.array([[w['qx'],w['qy']]for w in poses])
    acc=np.array([[w['ax'],w['ay']]for w in poses])
    return X,z,dict(full=estimate(y,session,z).tolist(),acc=estimate(y,session,acc).tolist(),
        mean=z.mean(0).tolist(),condition=float(np.linalg.cond(X)),singular=np.linalg.svd(X,compute_uv=False).tolist())

def prediction(poses,par,prior):
    X=design([w['yaw_deg']for w in poses],[w['name'][0]for w in poses])
    obs=np.array([[w['qx'],w['qy']]for w in poses])
    z=np.array(par['full'])
    y=[np.zeros_like(obs),np.broadcast_to(prior,obs.shape),np.broadcast_to(par['mean'],obs.shape),
       np.broadcast_to(z[:2],obs.shape),(X@z).reshape(-1,2),(X[:,2:]@z[2:]).reshape(-1,2),
       (X@par['acc']).reshape(-1,2)]
    results=[]
    for candidate,pred in zip(['fit1','mount','mean','body','full','floor','acc'],y):
        for w,p,e in zip(poses,pred,pred-obs):
            results.append(dict(model=candidate,pose=w['pose'],yaw_deg=w['yaw_deg'],x_deg=p[0],y_deg=p[1],
                                dx=e[0],dy=e[1],norm_deg=np.linalg.norm(e)))
    return results

def create(inputs,old,out):
    out.mkdir()
    dest=out/'开发'
    dest.mkdir()
    poses,urdf=observe(inputs,c.TRAIN,dest)
    c.require([w['name'] for w in poses]==[n for n in c.TRAIN for j in range(2)],'development counts')
    X,z,par=params(poses)
    remove=[]
    for i,w in enumerate(poses):
        other=poses[:i]+poses[i+1:]
        _,_,pp=params(other)
        beta=pp['full']
        remove.append(dict(omit=w['pose'],cond=pp['condition'],**dict(zip('bx by cx cy dx dy'.split(),beta)),
                            held_error=np.linalg.norm(X[2*i:2*i+2]@beta-z[i])))
    c.csv_out(dest/'逐一剔除.csv',remove)
    R=c.body.load(inputs[0],'D1L')['R']
    prior=np.rad2deg([np.arctan2(-R[1,2],R[1,1]),np.arctan2(-R[2,0],R[0,0])])
    np.testing.assert_allclose(rotate(prior),R,atol=1e-12)
    c.csv_out(dest/'静态预测.csv',prediction(poses,par,prior))
    lock=dict(estimate=par,prior=prior.tolist(),urdf=urdf,files=identity(inputs,old),
              pose=c.sha(dest/'姿态.csv'),window=c.sha(dest/'静止窗.csv'))
    c.write(out/'冻结.json',lock)
    print(lock['estimate'],flush=True)

def identity(inputs,old):
    root=Path(__file__).parent
    return {p.name:c.sha(p)for p in [root/'attitude.py',Path(__file__),root/'attitude_run.py',
        WORK/'plan.md',inputs[0]/'inputs.json',old/'SHA256SUMS',Path(c.__file__),Path(c.base.__file__)]}

def frozen(inputs,old,out):
    lock=c.load(out/'冻结.json')
    c.require(lock['files']==identity(inputs,old) and lock['pose']==c.sha(out/'开发/姿态.csv')
        and lock['window']==c.sha(out/'开发/静止窗.csv'),'frozen')
    return lock

def review(inputs,old,out):
    lock=frozen(inputs,old,out)
    dest=out/'复验'
    dest.mkdir()
    poses,urdf=observe(inputs,c.TEST,dest)
    c.require(urdf==lock['urdf'],'model')
    c.csv_out(dest/'静态预测.csv',prediction(poses,lock['estimate'],lock['prior']))

if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    {'train':create,'review':review}[stage](tuple(map(Path,files)),Path(old),Path(out))
