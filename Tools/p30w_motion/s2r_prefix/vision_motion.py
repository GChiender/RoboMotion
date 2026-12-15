"""Use only archived D and prior calibration. Output observations, never commands."""
from pathlib import Path
import json,sys
import numpy as np
import cv2
from s2r_passage import ground_eyes as eyes,ground_raw as source
from s2r_passage.ground_math import MS,span
from s2r_reserve.cam_math import mount,ray,estimate
from s2r_refuge.optic_math import corrections
from s2r_visibility.stamp_data import CLOCKS,jsonl,sha,require,table,write
from .vision_math import select,integrate,derotate,horizontal,expansion

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_prefix/vision'
START=ROOT/'unit_tests/task_p30w_s2r_lookahead/phase/正式/D.json'
PIN='009baad5a048df52659ba91621d249ef037192b57fc8b667a43e3241cf676a38'
MOTHER=source.D/'备份/全场母源.npz'
CAMS=eyes.CAMS
SCENES=('D1','D2','D1L','D1R','D2L','D2R')
SCANS=('raw11','early','late','nominal','smooth')

def anchors(raw):
    require(sha(START)==PIN,'starts')
    c=raw['cmd_t']
    edges=np.flatnonzero(np.diff(np.r_[0,np.any(raw['cmd']!=0,axis=1).astype(int),0])).reshape(-1,2)
    require(len(edges)==10,'edges')
    left={r['series']:r['start_ns'] for r in json.loads(START.read_text())['initial']}
    groups=[]
    for s in (30,140,300):
        groups.append((f'Q{s}',int(c[edges[0,1]])+s*1000*MS,0,6000,0))
    for b,key in enumerate(SCENES[:2]):
        i=6+2*b
        on=int(c[edges[i,0]])
        require(abs(on-left[key]-200*MS)<MS,'turn start')
        groups.append((key,left[key],-700,700,on))
        for off,name in enumerate(('L','R')):
            ix=i+off
            next_on=int(c[edges[ix+1,0]]) if ix<9 else int(c[-1])
            a=int(raw['edges'][3+2*b+off])
            require(c[edges[ix,1]]<a<next_on,'MIT transition')
            groups.append((key+name,a,-600,min(1700,(next_on-a)//MS),int(c[edges[ix,1]])))
    return groups


def matched(x0,x1):
    mask=np.zeros_like(x0)
    mask[16:339,16:624]=255
    p=cv2.goodFeaturesToTrack(x0,520,.005,5.,mask=mask,blockSize=5)
    if p is None:return np.empty((0,2)),np.empty((0,2)),np.array([],int),None
    p=p.reshape(-1,2)
    q,valid,back=eyes.track(x0,x1,p,0.)
    ij=(((p[valid]+q[valid])*.5)//[80.,60.]).astype(int)
    grid=ij[:,0]+8*ij[:,1]
    count=np.zeros(48,dtype=int)
    take=[]
    for i,k in enumerate(grid):
        if count[k]<3:count[k]+=1;take.append(i)
    return p[valid][take],q[valid][take],grid[take],float(np.median(back[valid])) if len(take) else None


def timing(cam,side,frames):
    s=np.array([r['seq'] for r in side])
    mono=np.array([r['v4l2_ns'] for r in side])
    unc=np.array([r['uncertainty_ns'] for r in side])
    ii=np.array([f['seq'] for f in frames])
    require(np.array_equal(s,np.arange(len(s))) and len(s)==5301,'IDs')
    correction=corrections(s,mono,ii,100.381904,21,unc)
    for f,dx in zip(frames,correction,strict=True):
        r=side[f['seq']]
        require(r['segment']==f['segment'] and r['idx']==f['idx'] and r['board_ns']==f['board_ns']
            and r['v4l2_ns']==f['mono'] and r['uncertainty_ns']==f['unc'] and r['camera']==cam,'raw clocks')
        meta=eyes.segment('D',cam,f['segment'])[f['idx']]
        require(r['host_ns']==meta['host_rx_mono_ns'],'receive stamp')
        f.update(host_ns=r['host_ns'],smooth=f['t']+round(dx*MS) if np.isfinite(dx) else None)
        yield f,eyes.decode(f),r['sha256']


def body(raw,a,b):
    t=raw['raw_imu_send_ns'];rates=raw['raw_imu'][:,3:6]
    w,gap,i,j=integrate(t,rates,a,b)
    jt=raw['send_ns']
    js=span(jt,a,b,4*MS)
    cs=span(raw['cmd_t'],a,b,50*MS)
    cs=cs[raw['cmd_t'][cs]<=b]
    gyro=np.linalg.norm(rates[i:j+1],axis=1).max()
    wheel=np.max(np.abs(raw['dq'][js,3::4]))
    active=np.any(raw['cmd'][cs]!=0)
    latest=max(int(raw['raw_imu_mono_ns'][j]),int(raw['mono_ns'][js[-1]]),int(raw['raw_cmd_mono_ns'][cs[-1]]))
    return w,dict(i0=int(t[i]),i1=int(t[j]),joint1=int(jt[js[-1]]),gap_us=gap/1000,gyro_peak=gyro,wheel_peak=wheel,
        cmd_active=int(active),quiet=int(not active and gyro<=.05 and wheel<=.1),ref_host=latest)


def score(raw,model,cam,aa,bb,feat,scan,origin,cap):
    p,q,cells,closure=feat
    a,b=aa['t'],bb['t']
    if scan=='smooth':a,b=aa['smooth'],bb['smooth']
    if scan in ('early','late'):
        delta=20*MS if scan=='late' else -20*MS
        a+=delta;b+=delta
    if a is None or b is None:return dict(state='clock')
    obs=dict(begin=a,end=b,begin_ms=(a-origin)/MS,end_ms=(b-origin)/MS,
             tracks=len(p),cells=len(np.unique(cells)),closure=closure)
    if eyes.quality([aa,bb])!='ok':return dict(obs,state='gap')
    try:w,j=body(raw,a,b)
    except ValueError as err:return dict(obs,state=str(err))
    dt=(b-a)*1e-9
    host=max(j['ref_host'],aa['host_ns'],bb['host_ns'])
    obs.update(j,host=host,rx_ms=(host-cap)/MS,eligible=int(host<=cap and b<=origin and max(j['i1'],j['joint1'])<=origin),
               gyro_x=w[0]/dt,gyro_y=w[1]/dt,gyro_z=w[2]/dt)
    if len(p)<18 or np.any(np.ptp(p,0)<[180.,70.]):return dict(obs,state='few')
    f,k,u,v,g,_,_=model[cam,'nominal' if scan=='nominal' else 'clock']
    R=mount(cam,[u,v,g])
    sp=ray(p,f,k)
    sq=ray(q,f,k)
    x,y=sp@R,sq@R
    try:
        z=estimate(sp,sq,R)/dt
        y0=derotate(x,y,w)
        trans,vert,full=horizontal(x,y0,cells,dt)
    except ValueError as err:return dict(obs,state=str(err))
    rawpx=np.median(np.linalg.norm(q-p,axis=1))
    px=np.linalg.norm(x-y0,axis=1)*f
    zoom=expansion(p,q,(bb['mono']-aa['mono'])*1e-9,cam)
    return dict(obs,state='ok',scale_rate=zoom,optic_x=z[0],optic_y=z[1],optic_z=z[2],flow_px=rawpx,
               residual_px=np.median(px),p90_px=np.percentile(px,90),tx=trans[0],ty=trans[1],tz=trans[2],
               horiz=np.linalg.norm(trans[:2]),vertical_px=vert*f,full_px=full*f,gain_px=(vert-full)*f)


def read():
    path,digest=CLOCKS['D']
    require(sha(path)==digest,'camera IDs')
    raw=source.source('D')
    with np.load(MOTHER) as obj:
        for field in ['mono_ns','raw_imu_mono_ns','raw_cmd_mono_ns']:
            raw[field]=obj[field]
            require(np.all(np.diff(raw[field])>0),'host')
        require(list(obj['imu_fields'][3:6])==['wx','wy','wz'],'gyro')
    frames=jsonl(path)
    model=eyes.camera_model()
    all_rows=[];images=[];events=[]
    for name,origin,lo,hi,se in anchors(raw):
        index=int(raw['send_ns'].searchsorted(origin,'left'))-1
        cap=int(raw['mono_ns'][index])
        gyro=int(raw['raw_imu_send_ns'].searchsorted(origin,'left'))-1
        vel=raw['dq'][index,3::4]
        ga=raw['raw_imu'][gyro,3:6]
        events.append(dict(event=name,anchor_ns=origin,se2_ns=se,command_offset_ms=(se-origin)/MS if se else None,
          bound_ns=int(raw['send_ns'][index]),bound_host_ns=cap,gyro_ns=int(raw['raw_imu_send_ns'][gyro]),
          wx=ga[0],wy=ga[1],wz=ga[2],wheel_max=np.abs(vel).max()))
        for k,cam in enumerate(CAMS):
            seq=eyes.frames('D',cam,origin+lo*MS,origin+hi*MS)
            prev=None
            for f,image,key in timing(cam,frames[k::2],seq):
                require(f['sha256']==key,'jpeg')
                images.append(dict(event=name,cam=cam,seq=f['seq'],segment=f['segment'],idx=f['idx'],
                    v4l2_ns=f['mono'],board_ns=f['board_ns'],adjusted_ns=f['t'],smooth_ns=f['smooth'],
                    host_ns=f['host_ns'],unc_ns=f['unc'],sha256=key))
                if prev:
                    u,last=prev
                    feat=matched(last,image)
                    for scan in (('raw11',) if name.startswith('Q') else SCANS):
                        row=score(raw,model,cam,u,f,feat,scan,origin,cap)
                        all_rows.append(dict(event=name,cam=cam,seq=f['seq'],prior=u['seq'],scan=scan,**row))
                prev=f,image
    return all_rows,images,events


def export(out,rows,images,events):
    out.mkdir()
    keys=dict.fromkeys(k for r in rows for k in r)
    table(out/'帧间.csv',[dict(keys,**r) for r in rows])
    table(out/'原帧.csv',images)
    table(out/'时点.csv',events)


if __name__=='__main__':
    data=read()
    export(Path(sys.argv[1]),*data)
    print(*(len(r) for r in data))
