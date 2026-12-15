"""Compare five camera geometries at the same real feature tracks and gyro times."""
from pathlib import Path
import csv
import sys
import numpy as np
from s2r_reserve import cam_fit
from s2r_reserve.cam_math import CENTER,estimate,mount
from s2r_refuge import optic_source as prior
from .intrinsic_math import fov,bearings,predict,project,OLD_F
from .intrinsic_source import header,clock,movement,CAMS,require
from .intrinsic_time import shifts


def modes(p):
    f,k,*ang=p[:5]
    return dict(legacy=(OLD_F,0.,[0.]*3),focal=(f,0.,[0.]*3),
                edge=(f*(1+k*(320/f)**2),0.,[0.]*3),
                radial=(f,k,[0.]*3),mount=(f,k,ang))


def field(cam,tag,part,val):
    f,k,ang=val
    x,y=fov(f,k,320),fov(f,k,180)
    d=fov(f,k,np.hypot(320,180))
    point=project(np.array([[np.tan(np.radians(30)),0,1.]]),f,k)[0]
    return dict(camera=cam,model=tag,part=part,f640=f,f96=f*.15,k=k,
                hfov_deg=x,vfov_deg=y,dfov_deg=d,center_ray_30deg_u96=47.5+.15*(point[0]-CENTER[0]),
                width_at_2m=4*np.tan(np.radians(.5*x)),right_deg=ang[0],down_deg=ang[1],axis_deg=ang[2])


def parameters(models):
    rows=[]
    for cam in CAMS:
        for tag,p in modes(models[cam,'clock']).items():rows.append(field(cam,tag,'all',p))
    for old in prior.src.load(prior.LENS/'模型.csv'):
        if old['method']=='clock' and old['part'] in ('first','second'):
            p=np.array([float(old[k]) for k in cam_fit.NAMES])
            rows.append(field(old['camera'],'mount',old['part'],modes(p)['mount']))
    return rows


def errors(q,model):
    event=q['event'];cam=q['cam']
    folder='开发' if event=='D1' else '复验'
    with np.load(prior.LENS/folder/'角点.npz',allow_pickle=False) as z:
        tracks=z[event+cam]
    u,v=tracks[:,1:3],tracks[:,3:5]
    idx=tracks[:,0].astype(int)
    n=len(q['t'])-1
    times=q['t']+11
    delta=q['integral'](times[:-1],times[1:])
    dist=np.linalg.norm(u-CENTER,axis=1)
    support=np.bincount(idx,minlength=n)>=8
    residual=[];signed=[];inside=[];angle=[]
    for tag,(f,k,ang) in modes(model).items():
        xy=predict(u,delta[idx],cam,f,k,ang)
        np.testing.assert_allclose(project(bearings(u,f,k),f,k),u,atol=1e-9,rtol=0)
        signed.append(xy-v)
        residual.append(np.linalg.norm(xy-v,axis=1))
        inside.append(((xy>=-.5)&(xy<[639.5,359.5])).all(1))
        a=bearings(u,f,k)
        b=bearings(v,f,k)
        move=mount(cam,ang)
        z=np.full(n,np.nan)
        for j in np.flatnonzero(support):
            m=idx==j
            z[j]=estimate(a[m],b[m],move)[2]
        if tag=='mount':
            np.testing.assert_allclose(np.degrees(z),q['z'][:,2],rtol=0,atol=1.e-9,equal_nan=True)
        angle.append(np.degrees(z-delta[:,2]))
    return dict(event=event,cam=cam,r=np.stack(residual,axis=1),
                inside=np.stack(inside,axis=1),angle=np.stack(angle,axis=1),
                radius=dist,idx=idx,dx=np.stack(signed,axis=1)[:,:,0])


def rms(x):return float(np.sqrt(np.mean(x*x)))


def detail(group,cam,seq,methods):
    parts=[z for z in seq if (cam=='both' or cam==z['cam']) and
           (z['event']==group or (group=='C' and z['event'].startswith('C')))]
    def cat(k):return np.concatenate([z[k] for z in parts])
    v,inside,angle,r,dx=map(cat,['r','inside','angle','radius','dx'])
    bins=[]
    for z in parts:
        for i in range(len(z['angle'])):
            vals=z['r'][z['idx']==i]
            good=vals[np.isfinite(vals).all(1)]
            if len(good)>=8:bins.append(np.median(good,axis=0))
    frame=np.array(bins)
    valid=np.isfinite(v).all(1)
    valid_z=np.isfinite(angle).all(1)
    out=[]
    for i,k in enumerate(methods):
        w=angle[valid_z,i]
        m=v[valid,i]
        out.append(dict(group=group,camera=cam,model=k,tracks=len(v),common=len(m),
            undefined=int((~np.isfinite(v[:,i])).sum()),outside=int((valid&~inside[:,i]).sum()),
            radius_gt280=int((valid&(r>280)).sum()),median_px=np.median(m),
            p95_px=np.percentile(m,95),rms_px=rms(m),median_96px=np.median(m)*.15,
            p95_96px=np.percentile(m,95)*.15,center_median=np.median(v[valid&(r<=180),i]),
            edge_median=np.median(v[valid&(r>280),i]),dx_median=np.median(dx[valid,i]),
            frames=len(angle),valid_frames=len(frame),frame_median=np.median(frame[:,i]),
            worse_frames=int((frame[:,i]>frame[:,0]).sum()),
            valid_z=len(w),z_rmse_deg=rms(w),z_p95_deg=np.percentile(abs(w),95)))
    return out


def write(dest,name,rows):
    with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(dest):
    require(not dest.exists(),'empty destination')
    hw=header()
    time=clock()
    data,meta=prior.read()
    print('rotation JPEG/gyro/tracks',meta['raw_unique_jpegs'],meta['raw_imu'],meta['points'],flush=True)
    models=cam_fit.locked(prior.LENS)
    params=parameters(models)
    seq=[errors(item,models[item['cam'],'clock']) for item in data]
    scores=[]
    for g in (*prior.EVENTS,'C'):
        for cam in (*CAMS,'both'):
            scores.extend(detail(g,cam,seq,modes(models[CAMS[0],'clock'])))
    for row in scores:
        if row['group'] in ('D2','C') and row['camera']=='both':print(row,flush=True)
    motion=movement()
    print('motion pairs',sum(r['paired'] for r in motion),flush=True)
    dest.mkdir()
    for name,rows in [('机身',hw),('时标',time),('视场',params),('投影',scores),('朝向',motion),('时差影响',shifts(data,models))]:
        write(dest,name,rows)


if __name__=='__main__':main(Path(sys.argv[1]))
