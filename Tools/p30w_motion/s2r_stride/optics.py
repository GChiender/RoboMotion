"""D long-turn frame pairs and frequency alias controls, offline only."""
from pathlib import Path
import json,sys
import numpy as np
import cv2
from s2r_pivot.sight_read import (timing,CLOCKS,CAMS,eyes,MS,require,jsonl,MOTHER,RAW,
    PRIOR,PIN,table,write,sha,sources,inverse,orientations,NAMES)
from s2r_initial.optic import shift
from .optics_math import metrics,omit,mean_rate,peak,fold,transfer

ROOT=Path(__file__).resolve().parents[3]
PERIOD=ROOT/'unit_tests/task_p30w_s2r_response/main/周期/D12_aligned_period.npz'
PERIOD_PIN='9b3b554f7310ab5c24519441607953921b17afa2d31e74d5780b796a91bc9573'
HERE=ROOT/'unit_tests/task_p30w_s2r_stride/optics'
LENSES=('clock','nominal','row')
SHIFTS=(0,-20,20,-100,100)


def events():
    require(sha(MOTHER)==RAW,'original D archive')
    with np.load(MOTHER) as z:
        t,u=z['raw_cmd_send_ns'],z['raw_cmd']
    ix=np.flatnonzero(np.diff(np.r_[0,(u[:,2]!=0).astype(int),0])).reshape(-1,2)
    require(len(ix)==6 and np.all(np.diff(t)>0),'command order')
    out={}
    for event,(i,j) in zip(NAMES,ix[-4:],strict=True):
        require(9_000*MS<t[j]-t[i]<11_000*MS and (u[i,2]>0)==event.endswith('L'),'command')
        out[event]=(int(t[i])+1500*MS,int(t[j])-1500*MS)
    return out


def measure(cam,lenses,a,b,head,tail):
    state=eyes.quality([head,tail])
    row=dict(first=head['seq'],last=tail['seq'],a_ns=head['t'],b_ns=tail['t'],state=state,
             seed_px=None,blocks=0,tracks=0,cells=0,closure_px=None,
             **{k+'_'+ax:None for k in LENSES for ax in 'xyz'})
    if state!='ok':return row
    low=lambda x:cv2.resize(x,(320,180),interpolation=cv2.INTER_AREA)
    dx,blocks=shift(low(a),low(b))
    row.update(seed_px=2*dx,blocks=blocks)
    mask=np.zeros_like(a)
    mask[16:339,16:624]=255
    x=cv2.goodFeaturesToTrack(a,520,.005,5.,mask=mask,blockSize=5)
    if x is None:return dict(row,state='few')
    x=x.reshape(-1,2)
    y,ok,closure=eyes.track(a,b,x,2*dx)
    x,y=x[ok],y[ok]
    cells=(((x+y)*.5)//[80.,60.]).astype(int)
    buckets=cells[:,0]+8*cells[:,1]
    count=np.zeros(48,dtype=int)
    take=[]
    for i,c in enumerate(buckets):
        if count[c]<3:count[c]+=1;take.append(i)
    row.update(tracks=len(take),cells=int(np.sum(count>0)),
               closure_px=float(np.median(closure[ok][take])) if take else None)
    if len(take)<18 or np.any(np.ptp(x[take],0)<[180,70]):return dict(row,state='few')
    dt=(tail['t']-head['t'])/MS
    try:
        fit={k:inverse(x[take],y[take],cam,lenses[cam,k],dt)*1000./dt for k in LENSES}
    except ValueError as exc:return dict(row,state=str(exc))
    for k,r in fit.items():row.update({k+'_'+ax:val for ax,val in zip('xyz',r,strict=True)})
    return row


def image_only(out,windows):
    path,digest=CLOCKS['D']
    require(sha(path)==digest,'frame index')
    sequence=jsonl(path)
    lenses=eyes.camera_model()
    frames=[];pairs=[]
    for event,(a,b) in windows.items():
        for k,cam in enumerate(CAMS):
            rows=eyes.frames('D',cam,a,b)
            require(rows[0]['t']-a<110*MS and b-rows[-1]['t']<110*MS,'side coverage')
            last=None
            for f,im,checked in timing(cam,sequence[k::2],rows):
                require(f['sha256']==checked,'JPEG digest')
                tags=dict(event=event,camera=cam)
                frames.append(dict(**tags,seq=f['seq'],segment=f['segment'],idx=f['idx'],
                   v4l2_ns=f['mono'],board_ns=f['board_ns'],t_ns=f['t'],host_ns=f['host_ns'],
                   unc_ns=f['unc'],sha256=checked))
                if last is not None:
                    pairs.append(dict(**tags,**measure(cam,lenses,last,im,prev,f)))
                last,prev=im,f
    table(out/'原帧.csv',frames)
    table(out/'光流.csv',pairs)
    print('raw frames',len(frames),'native intervals',len(pairs),'valid',sum(r['state']=='ok' for r in pairs),flush=True)
    return pairs


def refs():
    with np.load(MOTHER) as z:
        require(list(z['imu_fields'][3:6])==['wx','wy','wz'],'gyroscope convention')
        jt=z['send_ns'];q=z['q'][:,np.arange(16)%4!=3]
        it=z['raw_imu_send_ns'];w=z['raw_imu'][:,3:6]
        names=list(z['joint_names'])
        require(len(names)==16 and all(n.endswith('_foot_joint')==(i%4==3) for i,n in enumerate(names)),'order')
    traj={name:(t,z,limit) for name,t,z,limit in sources() if name!='sr9'}
    require(sha(PERIOD)==PERIOD_PIN,'period trace')
    with np.load(PERIOD) as z:
        traj['period']=(z['t'],z['x'][:,[4,5,6,3]],20*MS)
        require(np.array_equal(traj['full'][0],z['t']),'unaligned simulations')
    return jt,q,it,w,traj


def body_angles(item,a,b):
    t,xyzw,lim=item
    sl=slice(t.searchsorted(a[0])-1,t.searchsorted(b[-1])+1)
    z=orientations(t[sl],xyzw[sl],np.r_[a,b],lim)
    return (z[:len(a)].inv()*z[len(a):]).as_rotvec()*(1e9/(b-a))[:,None]


def crossview(pairs,frequencies,windows):
    result=[]
    for event,(origin,end) in windows.items():
        def stream(cam):
            rows=[r for r in pairs if r['camera']==cam and r['event']==event and r['state']=='ok']
            signal={lens:np.array([[r[lens+'_'+ax] for ax in 'xyz'] for r in rows]) for lens in LENSES}
            a,b=(np.array([r[k]-origin for r in rows])*1e-9 for k in ('a_ns','b_ns'))
            return a,b,signal
        for train,test in [CAMS,CAMS[::-1]]:
            a,b,x=stream(train)
            c,d,y=stream(test)
            row=next(r for r in frequencies if r['event']==event and r['camera']==train)
            f=row['leg_hz']
            fs=row['fs_hz']
            for lens in LENSES:
                for delta in (0,5,-5,10,-10):
                    shifted=delta*.001
                    for variant,extra in [('base',[]),('third',[3*f]),('mirror',[fs-3*f])]:
                        pred=transfer(a,b,x[lens],c+shifted,d+shifted,[f,2*f]+extra)
                        for ch,part in [('xy',slice(0,2)),('z',slice(2,3)),('xyz',slice(0,3))]:
                            result.append(dict(event=event,train_cam=train,test_cam=test,train_pairs=len(a),
                                test_pairs=len(c),lens=lens,delta_ms=delta,variant=variant,channel=ch,
                                leg_hz=f,candidate_hz=extra[0] if extra else None,
                                **metrics(y[lens][:,part],pred[:,part])))
    return result


def analyse(out,pairs,windows):
    jt,q,it,w,traj=refs()
    scores=[];samples=[];ranges=[];frequencies=[]
    for event,(start,end) in windows.items():
        sl=(it>start-MS*1000)&(it<end+MS*1000)
        t=it[sl];g=w[sl]
        require(t[0]<=start-900*MS and t[-1]>=end+900*MS,'pad')
        core=(t>start)&(t<=end)
        real=peak((t[core]-start)*1.e-9,g[core,:2],10.)
        combined=peak((t[core]-start)*1.e-9,g[core],10.)
        leg=(jt>start)&(jt<=end)
        require(np.max(np.diff(jt[leg]))<=4*MS,'leg gap')
        cadence=peak((jt[leg]-start)*1.e-9,q[leg],4.)
        signals={'gyro':g,'no_high':omit(t,g,5.5,7.5),'no_stride':omit(t,g,1.5,2.75)}
        for cam in CAMS:
            tags=dict(event=event,camera=cam)
            rows=[r for r in pairs if r['event']==event and r['camera']==cam]
            chosen=[r for r in rows if r['state']=='ok']
            require(len(chosen)>=20,'insufficient optical estimates')
            a,b=(np.array([r[k] for r in chosen],dtype=np.int64) for k in ('a_ns','b_ns'))
            mid=((a-start)+(b-start))*.5e-9
            f_cam=(rows[-1]['last']-rows[0]['first'])*1e9/(rows[-1]['b_ns']-rows[0]['a_ns'])
            valid_ns=int(np.sum(b-a))
            ranges.append(dict(**tags,start_ns=start,end_ns=end,first_seq=rows[0]['first'],last_seq=rows[-1]['last'],
                            total=len(rows),valid=len(chosen),few=sum(r['state']=='few' for r in rows),
                            supported_s=valid_ns*1e-9,available_s=(end-start)*1.e-9,gyro_samples=int(core.sum()),
                            leg_samples=int(leg.sum()),max_gap_us=np.max(np.diff(t))*1e-3))
            views={k:np.array([[r[k+'_'+ax] for ax in 'xyz'] for r in chosen]) for k in LENSES}
            for dt in SHIFTS:
                p=a+dt*MS;s=b+dt*MS
                refs_at={k:mean_rate(t,v,p,s) for k,v in signals.items()}
                refs_at.update({k:body_angles(chunk,p,s) for k,chunk in traj.items()})
                if dt==0:
                    for i,r in enumerate(chosen):
                        samples.append(dict(**tags,first=r['first'],last=r['last'],a_ns=r['a_ns'],b_ns=r['b_ns'],
                            **{k+'_'+ax:mat[i,j] for k,mat in refs_at.items() for j,ax in enumerate('xyz')}))
                    frequencies.append(dict(**tags,fs_hz=f_cam,leg_hz=cadence,gyro_xy_hz=real,gyro_xyz_hz=combined,gyro_xyz_folded=fold(combined,f_cam),
                        folded_hz=fold(real,f_cam),triple_hz=3*cadence,folded_triple_hz=fold(3*cadence,f_cam),
                        **{name+'_peak':peak(mid,v[:,:2],4.8) for name,v in {**views,**refs_at}.items()}))
                for lens,values in views.items():
                    if dt!=0 and lens!='clock':continue
                    for ref,matrix in refs_at.items():
                        for ch,part in [('xy',slice(0,2)),('z',slice(2,3))]:
                            scores.append(dict(**tags,lens=lens,shift_ms=dt,reference=ref,channel=ch,n=len(a),
                                      **metrics(values[:,part],matrix[:,part])))
    transfers=crossview(pairs,frequencies,windows)
    for title,rows in [('跨镜头',transfers),('频率',frequencies),('范围',ranges),('逐对',samples),('评分',scores)]:
        table(out/(title+'.csv'),rows)
    for row in frequencies:print(row)
    return scores


def main(out):
    windows=events()
    out.mkdir()
    pairs=image_only(out,windows)
    scores=analyse(out,pairs,windows)
    write(out/'复核.json',dict(device=False,offline=True,hardware_authorized=False,
       method='turn-core angular increments with image-only initialization',windows=windows,
       source=RAW,prior=PIN,period=PERIOD_PIN,lens=sha(eyes.LENS/'模型.csv'),indices=CLOCKS['D'][1],
       cv2=cv2.__version__,numpy=np.__version__,clock_offset_ms=11,shifts_ms=SHIFTS,
       code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('optics*.py'))},
       plan=sha(HERE/'plan.md'),files={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    print('score rows',len(scores))

if __name__=='__main__':main(Path(sys.argv[1]))
