"""Read the previous experiment from real inputs and add an overlapping C184 capture."""
import gzip,json
import numpy as np
from s2r_refuge import optic_source as prior
from s2r_refuge.optic_math import corrections
from s2r_reserve import cam_source as src
from s2r_reserve.cam_source import require,sha,V
from s2r_reserve.cam_eval import inverse
from s2r_reserve.cam_math import Integral
from s2r_visibility.stamp_data import decode,shift
from s2r_jointpatrol.optic_math import reason
from .optic_math import rotation,geodesic,GRID

SUMMARY=V/'驻停复核01/real/正式/补段.json'
META={
'video0':['4090a42572c461b7c5db74b03620d71c21de4b57730e9ec447fcb760d8ec6dd1','412a26c1dc374b2d91fbe635c0658c54c3797be01b038cb0f5fe57399177e780'],
'video2':['b93a9b4a67c3986068df2a9a1b404ca1e0688727f0a50e93a5c51709bd5395b9','ef8a7db73dbc7c3587fd90ca92a3b1e035fdc2a6931a329007dfac6f3c959793']}

def extra(meta,rows,old):
    require(sha(SUMMARY)=='90e02b8aff9b655fd6d9b44245fe3ca8245633ea354c55ccea79bdc8248b2f2d','summary')
    cfg=json.loads(SUMMARY.read_text())
    path=src.SESSIONS['C']/'raw/000184.jsonl.gz'
    require(sha(path)==cfg['raw_sha'],'C184')
    raw=[]
    with gzip.open(path) as f:
        for b in f:
            if b'"latentos/imu"' in b:
                _,_,topic,s=json.loads(b)
                require(topic=='latentos/imu','topic')
                x,v=src.decode('imu',bytes.fromhex(s))
                if cfg['start_ns']-100000000<=x<=cfg['end_ns']+60000000:
                    raw.append((x,v[3:6]))
    stamps,w=map(np.array,zip(*raw))
    t0=cfg['start_ns']
    g=(stamps-t0)*1.e-6
    h=Integral(g,w)
    model=prior.cam_fit.locked(prior.LENS)
    meta['added']=dict(summary=sha(SUMMARY),raw=cfg['raw_sha'],images=META,imu=len(raw),start=t0,end=cfg['end_ns'],shared_frames=0)
    out=[]
    for cam in src.CAMS:
        folder=src.SESSIONS['C']/'同步影像'/cam
        for suffix,d in zip(('jsonl','mjpg'),META[cam]):
            require(sha(folder/('0000061.'+suffix))==d,'C184 images')
        images=[]; idx=[]; last=None
        history=src.segment('C',cam,61)
        for r in history:
            t=r['board_unix_ns']
            if not t0<=t<=cfg['end_ns']:continue
            require(r['v4l2_flags']==73729 and r['epoch']==1 and t==r['v4l2_mono_ns']+r['clock_offset_ns'],'clock')
            img,digest=decode('C',cam,r)
            dx,n=shift(last,img) if last is not None else (0.,0)
            entry=dict(event='C184',camera=cam,seq=r['sequence'],segment=61,idx=r['idx'],board_ns=t,
                   dequeue_ns=r['board_dequeue_mono_ns']-r['v4l2_mono_ns'],uncertainty_ns=r['clock_uncertainty_ns'],
                   blocks=n,dx=dx,visual_deg=None,sha256=digest)
            rows['C184',cam,r['sequence']]=entry
            images.append(entry);idx.append(r['idx']);last=img
            ref=rows.get(('C6',cam,r['sequence']))
            if ref:
                require(ref['sha256']==digest and int(ref['board_ns'])==t,'C6 overlap')
                meta['added']['shared_frames']+=1
        seq=np.array([r['seq'] for r in images])
        require(np.array_equal(seq,np.arange(36310,36370)),'sequence')
        tt=(np.array([r['board_ns'] for r in images])-t0)*1.e-6
        _,tracks,_=src.observe(('C184',cam,images))
        z=[];points=[]
        for i,duration in enumerate(np.diff(tt)):
            q=tracks[tracks[:,0]==i]
            points.append(len(q))
            try:
                inc=np.degrees(inverse(q[:,1:3],q[:,3:],cam,model[cam,'clock'],duration))
            except ValueError as exc:
                if str(exc) not in ('few','degenerate'):raise
                inc=np.full(3,np.nan)
            z.append(inc)
        prev=next(x for x in old if x['event']=='C6' and x['cam']==cam)
        both,ib,jb=np.intersect1d(seq[1:],prev['seq'][1:],return_indices=True)
        require(len(both)>40,'C6 reference')
        np.testing.assert_allclose(np.array(z)[ib],prev['z'][jb],rtol=0,atol=1.e-9)
        clocks=np.array([[r[k] for r in history] for k in ('sequence','v4l2_mono_ns','board_dequeue_mono_ns','board_unix_ns','clock_uncertainty_ns')])
        out.append(dict(event='C184',cam=cam,seq=seq,idx=np.array(idx),z=np.array(z),points=points,t=tt,
                        g=g,w=w,integral=h,history=clocks))
    return out

def build(d,rows,period):
    ev,cam=d['event'],d['cam']
    t=d['t']
    shift=corrections(d['history'][0],d['history'][1],d['idx'],period,21,d['history'][4])
    out={}
    for i,n in enumerate(d['seq'][1:]):
        first=rows[ev,cam,int(n-1)]
        last=rows[ev,cam,int(n)]
        out[int(n)]=dict(event=ev,cam=cam,seq=int(n),points=d['points'][i],obs=d['z'][i],shift=shift[i:i+2],
                        wait=float(last['dequeue_ns'])*1.e-6,start=int(first['board_ns']),end=int(last['board_ns']),
                        sha=last['sha256'],previous=first['sha256'])
    for mode,ticks in (('raw',t),('smooth',t+shift)):
        idx=np.flatnonzero(np.isfinite(ticks[:-1]+ticks[1:]))
        carry=[out[int(d['seq'][j+1])] for j in idx]
        a=(ticks[idx,None]+GRID).ravel();b=(ticks[idx+1,None]+GRID).ravel()
        r=rotation(d['g'],d['w'],a,b).reshape(-1,len(GRID),3)
        e=np.degrees(d['integral'](a,b)).reshape(r.shape)
        sub=rotation(d['g'],d['w'],ticks[idx]+11,ticks[idx+1]+11,split=4)
        for j,item in enumerate(carry):
            item[mode]=r[j]
            if mode=='raw':
                item['linear']=e[j]
                item['numeric']=float(np.linalg.norm(sub[j]-r[j,31]))
    return out

def read():
    data,meta=prior.read()
    rows={(r['event'],r['camera'],int(r['seq'])):r for r in src.load(src.OLD/'原帧.csv')}
    data+=extra(meta,rows,data)
    obs={(d['event'],d['cam']):build(d,rows,meta['period_ms']) for d in data}
    all_rows=[]
    for e in list(prior.EVENTS)+['C184']:
        left,right=[obs[e,c] for c in src.CAMS]
        for n in sorted(set(left)|set(right)):
            pair=[x[n] for x in (left,right) if n in x]
            tag='unmatched'
            if len(pair)==2:
                skew=[(left[n][k]-right[n][k])*1.e-6 for k in ('start','end')]
                tag=reason(skew,[x['points'] for x in pair],[x['shift'] for x in pair])
                if tag=='ok' and not np.isfinite([x['obs'] for x in pair]).all():tag='invalid'
            for r in pair:
                r['status']=tag
                r['pair_ns']=min(x['start'] for x in pair)
                all_rows.append(r)
    return all_rows,meta
