"""Per interval monocular estimates. No gyro, action or simulation label enters the inverse fit."""
import csv,sys
from pathlib import Path
import numpy as np
from .cam_math import mount, ray, rolling, estimate, crossres, CENTER
from .cam_source import CAMS,TRAIN,TEST,OLD,load,table,require,sha,write
from .cam_fit import locked,inputs,TAGS

GROUPS=('all','inner','outer','upper','lower')


def regions(x,y):
    m=(x+y)*.5-CENTER
    inside=np.sum(m*m,axis=1)<=180**2
    upper=m[:,1]<0.
    return dict(all=np.ones(len(m),dtype=bool),inner=inside,outer=~inside,upper=upper,lower=~upper)


def inverse(x,y,cam,par,dt):
    f,k,u,v,w,shift,readout=par
    m=mount(cam,[u,v,w])
    a=ray(x,f,k);b=ray(y,f,k)
    # Correct the angular rate duration only, at constant rate, without observing IMU.
    if readout!=0:
        dt_row=dt+(y[:,1]-x[:,1])*readout/359.
        require(np.all(dt_row>0),'row duration')
        b=a+(b-a)*(dt/dt_row)[:,None]
        b=b/np.linalg.norm(b,axis=1)[:,None]
    return estimate(a,b,m)


def frame_results(path,cam,event,models):
    rows,tracks,start,stop,integral=inputs(path,event,cam)
    t=integral.t
    require(event in TEST+TRAIN,'event')
    locked_reference=np.degrees(integral(start+11.,stop+11.))
    raw=np.degrees(integral(start,stop))
    late=np.degrees(integral(start+70.,stop+70.))
    record=[];res=[]
    for method in TAGS:
        p=models[cam,method]
        f,k,u,v,w,shift,readout=p
        m=mount(cam,[u,v,w])
        z=np.degrees(integral(start+shift,stop+shift))
        indices=tracks[:,0].astype(int)
        x=tracks[:,1:3];y=tracks[:,3:]
        t0=start[indices]+rolling(x[:,1],shift,readout)
        t1=stop[indices]+rolling(y[:,1],shift,readout)
        predicted=integral(t0,t1)@m.T
        error=f*np.linalg.norm(crossres(ray(x,f,k),ray(y,f,k),predicted),axis=1)
        for i,row in enumerate(rows):
            ids=np.where(indices==i)[0]
            xy=x[ids];uv=y[ids];dt=stop[i]-start[i]
            groups=regions(xy,uv)
            for region in GROUPS:
                mask=groups[region]
                size=int(mask.sum())
                if size>0:
                    sub=error[ids[mask]]
                    res.append(dict(event=event,camera=cam,method=method,region=region,seq=row['seq'],n=size,
                              median_px=float(np.median(sub)),p90_px=float(np.percentile(sub,90))))
                if method!='clock' and region!='all':continue
                try:
                    a,b,c=np.degrees(inverse(xy[mask],uv[mask],cam,p,dt))
                    valid=True
                except ValueError as err:
                    if str(err) not in ('few','degenerate'):raise
                    a=b=c=None;valid=False
                record.append(dict(event=event,camera=cam,method=method,region=region,seq=row['seq'],points=size,
                    valid=int(valid),prior=float(row['dx_prior']),x_deg=a,y_deg=b,z_deg=c,
                    imu_x=z[i,0],imu_y=z[i,1],imu_z=z[i,2],locked_z=locked_reference[i,2],
                    zero_z=raw[i,2],late_z=late[i,2]))
    return record,res


def rms(x):return float(np.sqrt(np.mean(x*x)))


def metrics(rows):
    valid=[r for r in rows if r['valid']]
    fn=lambda k:np.array([r[k] for r in valid])
    empty=dict(prior_rmse=None,common_rmse=None,own_rmse=None,raw_rmse=None,late_rmse=None,
               x_rmse=None,y_rmse=None,absolute_p95=None,regressed=None,bias=None)
    if not valid:return dict(total=len(rows),n=0,**empty)
    prior=fn('prior')-fn('locked_z')
    shared=fn('z_deg')-fn('locked_z')
    e=fn('z_deg')-fn('imu_z')
    return dict(total=len(rows),n=len(valid),prior_rmse=rms(prior),common_rmse=rms(shared),own_rmse=rms(e),
        raw_rmse=rms(fn('z_deg')-fn('zero_z')),late_rmse=rms(fn('z_deg')-fn('late_z')),
        x_rmse=rms(fn('x_deg')-fn('imu_x')),y_rmse=rms(fn('y_deg')-fn('imu_y')),
        absolute_p95=np.percentile(abs(e),95),regressed=int(np.sum(abs(shared)>abs(prior))),bias=np.mean(e))


def summary(records,res,events):
    a=[];b=[]
    for e in list(events)+(['C'] if 'C1' in events else []):
        for cam in (*CAMS,'both'):
            def selected(r):return r['event'].startswith(e) and (cam=='both' or r['camera']==cam)
            subset=[r for r in records if selected(r)]
            subset2=[r for r in res if selected(r)]
            for method in TAGS:
                for region in GROUPS:
                    kw=dict(event=e,camera=cam,method=method,region=region)
                    if method=='clock' or region=='all':
                        a.append(dict(**kw,**metrics([r for r in subset if r['method']==method and r['region']==region])))
                    matching=[r for r in subset2 if r['method']==method and r['region']==region]
                    if matching:
                        xx=np.array([r['median_px'] for r in matching])
                        b.append(dict(**kw,n=len(xx),median_px=np.median(xx),p95_px=np.percentile(xx,95)))
    return a,b


def score(root,part):
    models=locked(root)
    folder=root/part
    dev=part=='开发'
    events=TRAIN if dev else TEST
    prior={(r['event'],r['camera'],r['seq']):r for r in load(OLD/'积分.csv')}
    rows=[];res=[]
    for event in events:
        for cam in CAMS:
            values,pixel=frame_results(folder,cam,event,models)
            rows.extend(values);res.extend(pixel)
    for r in rows:
        ref=prior[r['event'],r['camera'],r['seq']]
        require(float(ref['visual_deg'])==r['prior'] and abs(float(ref['gyro_locked_deg'])-r['locked_z'])<1e-8,'prior')
    scores,pixels=summary(rows,res,events)
    for name,data in [('逐帧',rows),('曲面',res),('对照',scores),('投影',pixels)]:
        table(folder/(name+'.csv'),data)
    for r in scores:
        if r['camera']=='both' and (dev or r['event'] in ['C','D2','D0']):
            print(r['event'],r['method'],r['region'],r['n'],r['total'],*(round(float(r[k]),4) if r[k] is not None else None
                  for k in ['prior_rmse','common_rmse','own_rmse','raw_rmse','late_rmse','x_rmse','y_rmse']),flush=True)


if __name__=='__main__':score(Path(sys.argv[1]),sys.argv[2])
