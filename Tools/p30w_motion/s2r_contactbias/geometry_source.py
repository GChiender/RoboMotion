"""Offline, hash-pinned static subsets of A-D, native FL RL FR RR."""
from pathlib import Path
import json
import numpy as np
from s2r_transfer import sessions as s
from s2r_transfer.stand import SOURCE,_load,boundaries
from s2r_hipphase.plant_run import rec,sha,need,ROOT
from s2r_passage.ground_raw import PINS,D,INPUT,FILES
from s2r_rgb.contact_static import Geometry,plane,unit,fit_rot,angle
from s2r_traction.speed import rotate
from .geometry_math import quiet,edge,MS

HERE=ROOT/'unit_tests/task_p30w_s2r_contactbias/geometry'
PREVIOUS=ROOT/'unit_tests/task_p30w_s2r_wheelphase/speed/正式/来源.json'

def select(r,lo,hi):
    need(list(r['joint_names'])==s.NAMES,'joint order')
    t,j,k=[r[tag+'send_ns'] for tag in ('raw_imu_','','raw_target_')]
    ii,jj,kk=[slice(*x.searchsorted([lo,hi])) for x in (t,j,k)]
    i,v=r['raw_imu'][ii],r['dq'][jj]
    if not quiet(t[ii],i,j[jj],v,lo,hi):return 'clock_or_moving'
    l=k[kk]
    if (len(l)<(hi-lo)/MS*.49 or l[0]-lo>4*MS or hi-l[-1]>4*MS or
            np.diff(l).min()<=0 or np.diff(l).max()>4*MS):return 'target_gap'
    z=r['raw_target'][kk]
    if 'state' in r:
        h=r['state'][jj]
        state,err,tau=h[:,:,5],h[:,:,6],h[:,:,2]
    else:
        state,err,tau=r['state_num'][jj],r['err_num'][jj],r['tau'][jj]
    if not (state==4096).all() or err.any():return 'joint_fault'
    q=r['q'][jj]
    need(np.isfinite(q).all() and np.isfinite(z).all() and np.isfinite(tau).all(),'nonfinite')
    quat=i[:,6:]
    need(np.max(abs(np.linalg.norm(quat,axis=1)-1))<.01,'orientation')
    mat=rotate(quat)
    a,_,b=np.linalg.svd(mat.mean(axis=0))
    R=a@b
    need(np.linalg.det(R)>.999,'rotation')
    acc=i[:,:3].mean(axis=0)
    return dict(lo=int(lo),hi=int(hi),q=np.median(q,axis=0),R=R,acc=unit(acc),
            tau=tau.mean(axis=0),mit=z.mean(axis=0),
            audit=dict(n_imu=len(i),n_q=len(q),n_mit=len(z),max_dq=abs(v).max(),
                gyro_peak=np.linalg.norm(i[:,3:6],axis=1).max(),g=np.linalg.norm(acc),
                accel_tilt_deg=angle(R[2],unit(acc)),q_span_max=np.ptp(q[:,s.LEGS],axis=0).max(),
                kp_leg_min=z[:,s.LEGS,3].min(),kp_leg_max=z[:,s.LEGS,3].max(),
                kd_wheel_min=z[:,3::4,4].min(),kd_wheel_max=z[:,3::4,4].max(),
                imu_gap_ms=np.diff(t[ii]).max()/MS,q_gap_ms=np.diff(j[jj]).max()/MS,
                mit_gap_ms=np.diff(l).max()/MS))

def capture():
    card,models=_load(SOURCE)
    need(card['urdf_sha256']==s.sha(s.URDF)==s.SHA,'URDF')
    g=Geometry(models['ref_j'].model)
    ref=g.m.qpos0[g.qi]
    need(not np.any(ref.reshape(4,4)[:,1:]),'reference outside hips')
    jobs,files=rec.records()
    def pin(p,h):
        need(s.sha(p)==h,'hash')
        files[str(p.relative_to(s.BASE))]=h
    for tag,(directory,_,hs) in s.SOURCES.items():
        p=s.BASE/'P30W_运动采集'/directory/'session.json'
        pin(p,hs[0])
        need(s.match(tag,json.loads(p.read_text())),'identity')
    series={}
    log=[]
    def add(key,tag,case,r,windows):
        for lo,hi in windows:
            item=select(r,lo,hi)
            result=item if isinstance(item,str) else 'ok'
            log.append(dict(key=key,session=tag,group=case,start_ns=int(lo),end_ns=int(hi),result=result))
            if result=='ok':
                series[key]=dict(**item,session=tag,group=case)
                return
    for job in jobs:
        name,on,off,r,*_=rec.extract(*job)
        add(name,'C','reference' if name=='左横移_003' else 'open',r,[(on-700*MS,on-100*MS)])
    need(len(series)==8 and '左横移_003' in series,'prefix')
    for k in s.CASES:
        d,meta=s.extract(k)
        for p,h in meta['source_sha256'].items():
            files[str(Path('P30W_运动采集')/meta['session']/p)]=h
        r=dict(state=d['state'],q=d['state'][:,:,0],dq=d['state'][:,:,1],joint_names=d['joint_names'],
               raw_imu=d['imu'],raw_target=d['target'],send_ns=d['state_board_ns'],
               raw_target_send_ns=d['target_board_ns'],raw_imu_send_ns=d['imu_board_ns'])
        b=int(d['start_ns'])
        if k=='A0':b=boundaries(d['target_board_ns'],d['target'],b)[2]
        add(k,k[0],'presit',r,[(b-600*MS,b-50*MS)])
    for trial in [*FILES,'D']:
        p=D/'备份/全场母源.npz' if trial=='D' else INPUT/(FILES[trial]+'.npz')
        pin(p,PINS[p])
        with np.load(p) as z:
            r={k:z[k] for k in ('send_ns','q','dq','tau','state_num','err_num','joint_names',
               'raw_imu','raw_imu_send_ns','raw_target','raw_target_send_ns')}
        if trial!='D':
            d=json.loads(p.with_suffix('.json').read_text())
            need(d['native_sha256']==PINS[p] and d['trial']['execution_status']=='aborted','label')
            pin(p.with_suffix('.json'),s.sha(p.with_suffix('.json')))
        ts=r['raw_target_send_ns']
        need(all(np.diff(r[key]).min()>0 for key in ('send_ns','raw_target_send_ns','raw_imu_send_ns')),'order')
        kd=r['raw_target'][:,3::4,4]
        enter=np.flatnonzero((kd[1:]==3).all(1)&(kd[:-1]==5).all(1))+1
        stop=np.flatnonzero((kd[1:]==5).all(1)&(kd[:-1]==3).all(1))+1
        need(len(enter)==len(stop) and (stop>enter).all(),'edges')
        spans=[(ts[i],ts[j]) for i,j in zip(enter,stop) if ts[j]-ts[i]>5_000*MS]
        need(len(spans)==(4 if trial=='D' else 1),'turns')

        if trial=='D':
            # First block includes its preceding short command. Two pairs share the middle rest.
            need(np.isclose((spans[0][0]-ts[enter[2]])*1e-9,1.54,atol=.01),'short pulse')
            edges=[('D_pre',ts[enter[2]],-1),('D_mid',spans[1][1],1),('D_post',spans[3][1],1)]
            group='Dturn'
        else:
            edges=[(trial+'_pre',spans[0][0],-1),(trial+'_post',spans[0][1],1)]
            group='Cturn_aborted'
        for key,at,sign in edges:
            def windows():
                for k in range(100,4501,100):
                    lo=at-(k+600)*MS if sign==-1 else at+k*MS
                    hi=lo+600*MS
                    if lo<ts[0] or hi>ts[-1]:break
                    if not np.all(kd[slice(*ts.searchsorted([lo,hi]))]==5):break
                    yield lo,hi
            add(key,key[0],group,r,windows())
    need(len(series)==24,'expected post-screen coverage')
    return g,ref,series,log,files,card
