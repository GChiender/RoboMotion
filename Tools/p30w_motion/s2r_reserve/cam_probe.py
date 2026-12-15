"""Diagnostics only, run after all original per-camera results have been frozen."""
from pathlib import Path
import sys,json,gzip
import numpy as np
from scipy.spatial.transform import Rotation as Rot,Slerp
from s2r_visibility.stamp import nomination,curve
from .cam_fit import locked,inputs
from .cam_source import V,SESSIONS,OLD,load,table,TRAIN,TEST,CAMS,sha,require,decode
from .cam_math import ray,mount,estimate,crossres
from .cam_eval import GROUPS,rms


def relative(t,q,s,e):
    dt=np.diff(t)
    require(np.all((dt>0)&(dt<=6)) and np.all(abs(np.linalg.norm(q,axis=1)-1)<=.02),'bad reference')
    require(np.all(np.asarray(e)>np.asarray(s)),'interval')
    fn=Slerp(t,Rot.from_quat(q))
    return (fn(s).inv()*fn(e)).as_rotvec(degrees=True)


def enabled(good,n,a,b):
    return n-1 in good and n in good and a and b


def shift_ray(x,d,w,s):
    point=Rot.from_rotvec(-w).apply(x*d[:,None])-[s,0,0]
    return point/np.linalg.norm(point,axis=1)[:,None]


def orientation(root):
    tags={int(r['board_ns']):r['event'] for r in load(OLD/'惯导.csv')}
    source=json.loads((OLD/'依据.json').read_text())
    raw={}
    for name,spec in source['raw_C'].items():
        f=SESSIONS['C']/'raw'/name
        require(sha(f)==spec['sha256'],'raw')
        with gzip.open(f,'rb') as fp:
            for line in fp:
                if b'"latentos/imu"' not in line:continue
                _,_,topic,body=json.loads(line)
                if topic!='latentos/imu':continue
                ts,v=decode('imu',bytes.fromhex(body))
                if ts in tags:raw[ts]=v
    with np.load(V.parent/'备份/全场母源.npz') as z:
        t=z['raw_imu_send_ns'];w=z['raw_imu']
        for k,e in tags.items():
            if e[0]=='D':
                i=np.searchsorted(t,k)
                require(t[i]==k,'D time')
                raw[k]=w[i]
    return raw


def measure(folder,events,raw):
    prior=load(folder/'三轴.csv');motion=load(folder/'逐帧.csv')
    other=load(OLD/'逐对.csv')
    frames=[];cells={};pairs=[]
    for e in events:
        z=[r for r in prior if r['event']==e]
        t=np.array([int(r['board_ns']) for r in z]);base=t[0]
        signals=np.array([raw[i] for i in t])
        require(np.array_equal(signals[:,3:6],np.array([[float(r[k]) for k in ('wx','wy','wz')]for r in z])),'gyro')
        q=signals[:,6:]
        common={}
        for cam in CAMS:
            rows,x,begin,end,integ=inputs(folder,e,cam)
            s=np.array([int(r['begin_ns'])for r in rows])
            f=np.array([int(r['end_ns'])for r in rows])
            obs=relative((t-base)*1e-6,q,begin+11.,end+11.)
            imu=np.degrees(integ(begin+11.,end+11.))
            expected=curve(t,np.degrees(signals[:,5]),s,f)
            require(np.max(abs(imu[:,2]-expected[161]))<1.e-9,'wz')
            for region in GROUPS:
                cur=[r for r in motion if r['event']==e and r['camera']==cam and r['method']=='clock' and r['region']==region]
                require([r['seq']for r in cur]==[r['seq']for r in rows],'order')
                keep=np.array([r['valid']=='1' for r in cur])
                cells[e,cam,region]=(expected[:,keep],np.array([float(r['z_deg'])for r in cur if r['valid']=='1']))
                if region!='all':continue
                for i,r in enumerate(cur):
                    if not keep[i]:continue
                    n=int(r['seq'])
                    item=dict(event=e,camera=cam,seq=n,original=float(r['prior']))
                    for j,k in enumerate('xyz'):
                        item['quat_'+k]=obs[i,j];item['gyro_'+k]=imu[i,j];item['opt_'+k]=float(r[k+'_deg'])
                    common[cam,n]=item
                    frames.append(item)
        allowed={int(r['seq']) for r in other if r['event']==e and r['within']=='1'}
        for i in sorted(allowed):
            a,b=(common.get((cam,i))for cam in CAMS)
            if not enabled(allowed,i,a,b):continue
            rec=dict(event=e,camera='average',seq=i)
            for k in a:
                if k not in rec:rec[k]=(a[k]+b[k])/2
            pairs.append(rec)
    return frames,cells,pairs


def summary(frames,cells,pairs):
    stage=[];profile=[]
    for e in (*TRAIN,*TEST,'C'):
        for cam in (*CAMS,'both','average'):
            rows=[r for r in frames+pairs if r['event'].startswith(e) and
                 (r['camera']==cam or cam=='both' and r['camera']!='average')]
            take=lambda k:np.array([r[k]for r in rows])
            for axis in 'xyz':
                gyro=take('gyro_'+axis);opt=take('opt_'+axis);q=take('quat_'+axis)
                stage.append(dict(event=e,camera=cam,axis=axis,n=len(q),gyro_rms=rms(gyro),
                             gyro_quat=rms(gyro-q),opt_quat=rms(opt-q),opt_gyro=rms(opt-gyro),
                             prior_quat=rms(take('original')-q) if axis=='z' else None,
                             prior_gyro=rms(take('original')-gyro) if axis=='z' else None,
                             max_opt_gyro=np.max(abs(opt-gyro))))
            if cam=='average':continue
            for region in GROUPS:
                data=[v for (ev,c,k),v in cells.items() if ev.startswith(e) and (c==cam or cam=='both') and k==region]
                y=np.hstack([i for i,j in data]);x=np.hstack([j for i,j in data])
                profile.append(dict(event=e,camera=cam,region=region,n=len(x),**nomination(y,x)))
    return stage,profile


def probe(root,parameters):
    rows=[]
    for cam in CAMS:
        _,tracks,*_=inputs(root/'开发','D1',cam)
        p=parameters[cam,'clock'];m=mount(cam,p[2:5])
        w=np.radians([0.,0.,6.])
        for i in range(0,224,10):
            xy=tracks[tracks[:,0]==i,1:3]
            a=ray(xy,*p[:2])
            for scene in ('near','far','mixed'):
                depth=np.where(xy[:,1]<180,5.,1.) if scene=='mixed' else np.full(len(xy),2. if scene=='near' else 5.)
                for dx in [0.,.02,-.02]:
                    q=shift_ray(a,depth,m@w,dx)
                    vis=estimate(a,q,m)
                    diff=np.degrees(vis-w)
                    residual=np.linalg.norm(crossres(a,q,np.tile(m@vis,(len(q),1))),axis=1)*p[0]
                    rows.append(dict(camera=cam,idx=i,scene=scene,translation_m=dx,true_z_deg=6.,n=len(xy),
                                  tilt_error_deg=np.linalg.norm(diff[:2]),z_error_deg=diff[2],median_px=np.median(residual)))
    return rows


def run(root):
    params=locked(root)
    raw=orientation(root)
    a,c,p=measure(root/'开发',TRAIN,raw)
    b,d,q=measure(root/'复验',TEST,raw)
    metrics,phases=summary(a+b,{**c,**d},p+q)
    lamps=probe(root,params)
    for name,data in [('三轴对照',metrics),('姿态增量',a+b),('双路均值',p+q),('时移检验',phases),('平移反例',lamps)]:
        table(root/(name+'.csv'),data)
    for r in metrics:
        if r['event'] in ('D2','C') and r['camera'] in ('both','average'):print(r)


if __name__=='__main__':run(Path(sys.argv[1]))
