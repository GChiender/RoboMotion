"""Wheel reaction in short clips. Measured residual is conditional on the fit1 motor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
import numpy as np
import mujoco as mj
from s2r_contact import selection as s,stratify,body
from .grid import plant,cached,TRAIN,CHECK,W,require,sha,write,csv_out
from .axle import average,balance


def torque(axis,lever,frame,local):
    f,spin=np.asarray(local).reshape(2,3)@np.asarray(frame).reshape(3,3)
    return np.dot(axis,np.cross(lever,f)+spin)


def miss(value,low,high):
    require(np.all(low<=high),'empty interval')
    return value-np.clip(value,low,high)


def measured(x,m):
    t=x['t']
    idx=x['tu'].searchsorted(t,'right')-1
    require(min(idx)>=0 and (t-x['tu'][idx]).max()<10_000_000,'gyro gap')
    state=x['state']
    carrier=s.mechanics(m,state[:,:,0],state[:,:,1],x['imu'][idx,3:6]@x['R'].T)
    tc=x['tc']
    sl=slice(tc.searchsorted(t[0]-5_500_000,'right')-1,tc.searchsorted(t[-1],'right'))
    r=x['u'][sl,3::4]
    require(np.all(r[:,:,[0,2,3,4,5]]==[0.,0.,0.,3.,60.]),'unexpected MIT')
    u=np.stack([average(t,tc[sl],a,5_500_000) for a in r[:,:,1].T],axis=1)
    return carrier,u


def trial(bot,par,x,k,i):
    leg=s.LEGS[k]
    m=bot.model
    geom=m.geom(leg+'_foot_0').id
    j=m.joint(leg+'_foot_joint')
    vi=j.dofadr[0]
    step=mj.mj_step
    samples=[]
    force=np.zeros(6)
    def track(m,d):
        step(m,d)
        joint=(d.efc_type==mj.mjtConstraint.mjCNSTR_FRICTION_DOF)&(d.efc_id==vi)
        dry=d.efc_force[joint].sum()
        compare=d.qfrc_constraint[vi]-dry
        val=normal=0.
        for a in np.flatnonzero((d.contact.geom==geom).any(axis=1)):
            c=d.contact[a]
            require(0 in c.geom,'not floor')
            mj.mj_contactForce(m,d,a,force)
            normal+=force[0]
            val+=(1 if c.geom[1]==geom else -1)*torque(d.xaxis[j.id],c.pos-d.xanchor[j.id],c.frame,force)
        samples.append((m.opt.timestep,val,normal,abs(compare-val),dry,d.qfrc_actuator[vi]))
    with patch.object(mj,'mj_step',track):
        trace=body.segment(bot,par,x,i,16,False,False)
    h,val,load,check,dry,motor=np.asarray(samples).T
    require(abs(h.sum()-(x['t'][i+16]-x['t'][i])*1e-9)<1e-10 and check.max()<1e-7,
            'projection or time '+str(check.max()))
    def mean(u):return float(u@h/h.sum())
    return trace['q_or_v_error'][:,s.W[k]],dict(reaction=mean(val),normal_N=mean(load),peak_N=float(load.max()),
          dry=mean(dry),motor=mean(motor),check=float(check.max()),substeps=len(h))


def one(args):
    src,name,key,p=args
    bot,par=plant(W,p)
    x=cached(src,name)
    carrier,u=measured(x,bot.model)
    segments=stratify.slices(x['label'])
    with np.load(src.parent/'分载核验'/(name+'_wheel.npz')) as z:
        np.testing.assert_array_equal(z['segments'],segments)
        ref=z['records'][:,0]
    rows=[]
    for l,(k,mode,i) in enumerate(segments):
        indices=np.arange(i,i+17)
        t=x['t'][indices]
        v=x['state'][indices,s.W[k],1]
        lo,hi=balance(v[:,None],carrier[indices,k,None],u[indices[:-1],k,None],np.diff(t)[:,None]*1.e-9)
        error,q=trial(bot,par,x,k,i)
        if key=='wheel':np.testing.assert_array_equal(error,ref[l])
        rows.append(dict(source=name,model=key,mode=mode,leg=s.LEGS[k],start=int(t[0]),stop=int(t[-1]),
                         lower=float(lo[0]),upper=float(hi[0]),**q,miss=float(miss(q['reaction'],lo[0],hi[0])),
                         mse=float(np.mean(error**2)),end=float(error[-1])))
    return rows


def run(src,frozen,out):
    models=json.loads(frozen.read_text())['models']
    names=TRAIN+CHECK
    for name in names:measured(cached(src,name),plant(W,models['wheel'][1])[0].model)
    out.mkdir()
    write(out/'design.json',dict(model=sha(frozen),code=sha(Path(__file__)),assumed=W,interval_ms=32))
    jobs=[(src,n,k,models[k][1]) for n in names for k in ('wheel','contact')]
    with ProcessPoolExecutor(max_workers=8) as pool:rows=sum(pool.map(one,jobs),[])
    csv_out(out/'逐窗.csv',rows)
    summary=[]
    for group in ('D1','D2','C'):
        for mode in (-1,1):
            for key in ('wheel','contact'):
                r=[q for q in rows if q['source'].startswith(group) and q['mode']==mode and q['model']==key]
                rm=lambda a:float(np.mean(np.square(a))**.5)
                value=lambda k:np.array([q[k] for q in r])
                row=dict(group=group,mode=mode,model=key,n=len(r),speed=float(value('mse').mean()**.5),
                         residual=rm(miss(np.zeros(len(r)),value('lower'),value('upper'))),
                         sim=rm(value('reaction')),miss=rm(value('miss')),maxcheck=max(value('check')),
                         load_N=value('normal_N').mean(),max_N=max(value('peak_N')))
                print(group,mode,key,len(r),*[round(row[k],5) for k in ('speed','residual','sim','miss','load_N')])
                summary.append(row)
    csv_out(out/'分组.csv',summary)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
