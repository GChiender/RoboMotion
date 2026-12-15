"""Static consistency check."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import mujoco as mj
from s2r.native import world
from s2r.identify import SHA,write
from .contact import NAMES,LEGS,ids,relative,RADIUS,HALF,windows

WIDTH=200_000_000

def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def up(xyzw):
    x,y,z,w=np.moveaxis(unit(xyzw),-1,0)
    return np.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),axis=-1)


def plane(centres,axes):
    n=np.array([0.,0.,1.])
    for _ in range(8):
        az=axes@n
        ext=RADIUS*np.sqrt(1.-az**2)+HALF*abs(az)
        adjusted=centres-ext[:,None]*n
        _,_,vh=np.linalg.svd(adjusted-adjusted.mean(0),full_matrices=False)
        n=vh[-1]*np.sign(vh[-1,2])
    return n,float(relative(centres@n,axes@n).max())


def steady(v,gyro,cmd,acc):
    return bool(np.max(abs(v))<.05 and np.max(np.linalg.norm(gyro,axis=1))<.03
             and not np.any(cmd) and 9.5<=np.linalg.norm(np.mean(acc,axis=0))<=10.1)


def fit_rot(src,dst):
    # Vector in raw IMU frame -> estimated body vector. Fixed zero yaw.
    x,y,z=src
    alpha=np.arctan2(y,z)-np.arcsin(dst[1]/np.hypot(y,z))
    c,s=np.cos(alpha),np.sin(alpha)
    rx=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    z1=y*s+z*c
    beta=np.arcsin(dst[0]/np.hypot(x,z1))-np.arctan2(x,z1)
    c,s=np.cos(beta),np.sin(beta)
    ry=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    return ry@rx,float(np.degrees(alpha)),float(np.degrees(beta))


def latest(mask):
    edge=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    for i,j in reversed(list(zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)))):
        if j-i>=5:return slice(int(i),int(j))
    raise ValueError('no continuous one second')


class Geometry:
    def __init__(self,m):
        self.m=m
        self.d=mj.MjData(m)
        self.d.qpos[:7]=[0.,0.,1.5,1.,0.,0.,0.]
        self.geoms=list(ids(m))
        self.qi=m.jnt_qposadr[[m.joint(n).id for n in NAMES]]
    def __call__(self,q):
        self.d.qpos[self.qi]=q
        mj.mj_fwdPosition(self.m,self.d)
        return self.d.geom_xpos[self.geoms].copy(),self.d.geom_xmat[self.geoms][:,[2,5,8]].copy()


def angle(x,y):
    return float(np.degrees(np.arccos(np.clip(x@y,-1.,1.))))


def static_windows(raw,split,geometry):
    def rows(k,a,b,ms):
        t=raw[k+'_board_ns']
        i,j=t.searchsorted([a,b])
        if i<1 or j>=len(t) or j<=i or np.max(np.diff(t[i-1:j+1]))>ms*1_000_000:
            return None
        return raw[k][i:j]
    end=raw['turn_command_board_ns'][split*2,0]
    start=raw['state_board_ns'][0] if split==0 else raw['turn_command_board_ns'][1,1]
    left=end-WIDTH*((end-start)//WIDTH)
    out=[]
    for a in range(int(left),int(end),WIDTH):
        b=a+WIDTH
        im=rows('imu',a,b,10);s=rows('state',a,b,4);cmd=rows('cmd',a,b,100);target=rows('target',a,b,4)
        row=dict(start=a,end=b,valid=False)
        if (im is not None and s is not None and cmd is not None and target is not None
                and steady(s[:,:,1],im[:,3:6],cmd,im[:,:3])
                and (s[:,:,5]==4096).all() and (s[:,:,6]==0).all()):
            centres,axes=geometry(np.median(s[:,:,0],axis=0))
            n,res=plane(centres,axes)
            u=unit(up(im[:,6:10]).mean(0));acc=unit(im[:,:3].mean(0))
            row.update(valid=True,n=n.tolist(),u=u.tolist(),acc=acc.tolist(),
                imu_to_acc_deg=angle(u,acc),plane_range_mm=1000*res,
                centres=centres.tolist(),axes=axes.tolist(),
                max_abs_dq=float(np.max(abs(s[:,:,1]))),peak_gyro=float(np.linalg.norm(im[:,3:6],axis=1).max()))
        out.append(row)
    use=latest([r['valid'] for r in out])
    return end,out[use],out


def score(windows,R):
    for row in windows:
        u=np.array(row['u']);c=np.array(row['centres']);a=np.array(row['axes'])
        for key,normal in [('raw',u),('fit',R@u),('acc',np.array(row['acc']))]:
            h=1000*relative(c@normal,a@normal)
            row[key+'_gap_mm']=h.tolist()
            row[key+'_span_mm']=float(max(h))
    return {k:np.quantile([r[k] for r in windows],[0,.5,1]).tolist() for k in (
             'raw_span_mm','fit_span_mm','acc_span_mm','plane_range_mm','imu_to_acc_deg','max_abs_dq','peak_gyro')}


def direction(p,geo,R):
    with np.load(p) as z:
        ts=z['board_ns'];q=z['real_q'];norm=up(z['real_attitude'][:,[1,2,3,0]])
        ref=z['real_gap'];eff=z['real_flag_balance'];mit=z['real_flag_command']
        out={}
        for k,mask in windows(ts,z['edges']).items():
            records=[]
            for state,n in zip(q[mask],norm[mask]):
                centres,axes=geo(state)
                records.append([relative(centres@v,axes@v) for v in (n,R@n)])
            base,fit=np.stack(records).transpose(1,0,2)
            np.testing.assert_allclose(base,ref[mask],atol=1e-12,rtol=0.)
            out[k]={}
            for label,gap in [('base',base),('fit',fit)]:
                load=gap<=.0005
                agree=(load==eff[mask])&(eff[mask]==mit[mask])
                out[k][label]=dict(gap_med_mm=np.median(gap*1000.,axis=0).tolist(),
                             disagreement=(load!=eff[mask]).mean(0).tolist(),unknown=(~agree).mean(0).tolist())
    return out


def run(path,out):
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    if digest(path)!=SHA:raise ValueError('wrong source')
    raw=dict(np.load(path))
    if list(raw['joint_names'])!=NAMES:raise ValueError('order')
    w=world()
    geo=Geometry(w.model)
    record={}
    for i,label in enumerate(('first','second')):
        edge,block,search=static_windows(raw,i,geo)
        if i==0:
            u,n=(unit(np.mean([r[k] for r in block],axis=0)) for k in ('u','n'))
            R,a,b=fit_rot(u,n)
            lock=out/'static_frozen.json'
            write(lock,dict(fit='first pre-turn nearest >=1s only',first_start=block[0]['start'],
                first_end=block[-1]['end'],R=R.tolist(),alpha_deg=a,beta_deg=b,source=SHA,
                program=digest(Path(__file__)),window_ns=WIDTH,axes=LEGS))
            pin=digest(lock)
            print('alpha beta',a,b)
        if digest(lock)!=pin or (i>0 and block[0]['start']<json.loads(lock.read_text())['first_end']):
            raise ValueError('freeze or overlap')
        R=np.array(json.loads(lock.read_text())['R'])
        stats=score(block,R)
        record[label]=dict(edge=int(edge),start_offset_ms=float((block[0]['start']-edge)/1e6),
            end_offset_ms=float((block[-1]['end']-edge)/1e6),candidate=[r['valid'] for r in search],
            windows=block,stats=stats,direction=direction(out/(label+'.npz'),geo,R))
        print(label,len(block),record[label]['start_offset_ms'],record[label]['end_offset_ms'],stats)
        print(record[label]['direction'])
    write(out/'static.json',dict(frozen_sha256=pin,**record))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
