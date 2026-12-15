"""Retrospective geometry sensitivity, axis-wise scores, and numerical consistency."""
from pathlib import Path
import itertools,sys
import numpy as np
from .attitude_observe import c,st,Geometry,up,unit,plane,fit_rot,angle,estimate,rotate,frozen
from .attitude_run import NAMES
mj=c.mj

def score(out):
    stats=[]
    axes=[]
    for phase in ('开发','复验'):
        dest=out/phase
        static=c.read(dest/'静态预测.csv')
        for model in list(dict.fromkeys(r['model'] for r in static)):
            values=np.array([float(r['norm_deg'])for r in static if r['model']==model])
            stats.append(dict(phase=phase,model=model,poses=len(values),rms_deg=c.RMS(values),max_deg=values.max()))
        for item in c.read(dest/'轨迹.csv'):
            with np.load(dest/item['file']) as f:z=dict(f)
            v,q,g=c.base.errors(z,'sim')
            labels=[*z['axes'],'gx','gy','gz']
            errors=np.concatenate([q,v,g],axis=3)
            for j,model in enumerate(NAMES):
                for h in (20,100,200):
                    vals=(errors[:,j,h//20-1]**2).mean(0)**.5
                    for k,(axis,e)in enumerate(zip(labels,vals)):
                        axes.append(dict(phase=phase,source=item['source'],segment=item['segment'],horizon_ms=h,
                            model=model,axis=axis,n=len(v),unit='rad' if k<12 else 'rad/s',
                            rmse=e,limit=[.02,.15,.05][int(k>=12)+int(k>=16)]))
    c.csv_out(out/'静态误差.csv',stats)
    c.csv_out(out/'分向逐轴.csv',axes)

def geometry(inputs,out,lock):
    g=Geometry(st._load(st.SOURCE)[1]['ref_j'].model)
    data=[]
    source=c.read(out/'开发/姿态.csv')
    for row in source:
        d,_=c.s.state.source(inputs,row['name'])
        wins=[]
        for w in c.read(out/'开发/静止窗.csv'):
            if w['pose']!=row['pose']:continue
            a,b=int(w['start']),int(w['end'])
            def region(k):
                return d[k][slice(*d[k+'_board_ns'].searchsorted([a,b]))]
            q=np.median(region('state')[:,:,0],axis=0)
            p,u=g(q)
            f=region('imu')[:,6:]
            iq=unit(up(f).mean(0))
            wins.append((p,u,iq))
        data.append(wins)
    variants=[('base','0000',[0]*4)]
    for k in (1,2):
        for signs in itertools.product([-1,1],repeat=4):
            variants.append((str(k),' '.join(map(str,signs)),np.array(signs)*k))
    y=np.array([float(w['yaw_deg'])for w in source])
    s=[w['name'][0] for w in source]
    checks=[]
    for step,signs,offset in variants:
        observations=[]
        for wins in data:
            samples=[]
            for p,u,iq in wins:
                n,_=plane(p+np.outer(offset,[0.,0.,.001]),u)
                samples.append(fit_rot(iq,n)[1:])
            observations.append(np.mean(samples,axis=0))
        params=estimate(y,s,observations)
        if step=='base':np.testing.assert_allclose(params,lock['estimate']['full'],rtol=0,atol=1e-10)
        checks.append(dict(mm=step,sign_FL_RL_FR_RR=signs,**dict(zip('bx by cx cy dx dy'.split(),params))))
    c.csv_out(out/'轮高扰动.csv',checks)

def exact(inputs,out,lock):
    # Compare approximate linear tilt model with the nonlinear transform on each static frame.
    g=Geometry(st._load(st.SOURCE)[1]['ref_j'].model)
    b=np.array(lock['estimate']['full'])
    B=rotate(b[:2])
    rows=[]
    for phase in ('开发','复验'):
        for w in c.read(out/phase/'静止窗.csv'):
            d,_=c.s.state.source(inputs,w['name'])
            a,h=int(w['start']),int(w['end'])
            def region(k):
                return d[k][slice(*d[k+'_board_ns'].searchsorted([a,h]))]
            q=np.median(region('state')[:,:,0],axis=0)
            n,_=plane(*g(q))
            f=region('imu')[:,6:]
            S=rotate(b[2:4] if w['name'][0]=='C' else b[4:])
            Q=np.zeros((len(f),9))
            for r,i in zip(Q,f):mj.mju_quat2Mat(r,unit(i[[3,0,1,2]].astype(float)))
            y=np.deg2rad(float(w['yaw_deg']))
            v=np.array([[np.cos(y),np.sin(y)],[-np.sin(y),np.cos(y)]])
            z=b[:2]+v@(b[2:4] if w['name'][0]=='C' else b[4:])
            p=unit(B@Q.mean(0).reshape(3,3).T@S[:,2])
            linear=unit(rotate(z)@up(f).mean(0))
            rows.append(dict(phase=phase,pose=w['pose'],start=a,nonlinear_deg=angle(n,p),
                             linear_deg=angle(n,linear),approximation_deg=angle(p,linear)))
    c.csv_out(out/'坐标核验.csv',rows)

if __name__=='__main__':
    *inputs,old,out=map(Path,sys.argv[1:])
    inputs=tuple(inputs)
    lock=frozen(inputs,old,out)
    score(out)
    geometry(inputs,out,lock)
    exact(inputs,out,lock)
