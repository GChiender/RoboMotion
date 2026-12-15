"""Direct endpoint registration from two independent JPEG streams. No sensor seed."""
from functools import lru_cache
import json
import numpy as np
import cv2
from s2r_reserve.cam_source import SESSIONS,segment,track
from s2r_reserve.cam_eval import inverse
from s2r_reserve.cam_fit import locked
from .ground_raw import D,MS,sha,require
import hashlib
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
CAMS=('video0','video2')
LENS=D/'视觉/横穿余量01/cam'
def camera_model():
    require(sha(LENS/'模型.csv')=='71023929fe8e25c1dfa41e5950b2b83c0bfea221a47217a6ea555d9be24690f2','calibration')
    return locked(LENS)

@lru_cache(maxsize=4)
def index(batch,cam):
    clocks=[]
    for p in sorted((SESSIONS[batch]/'同步影像'/cam).glob('0*.jsonl')):
        with p.open() as f:
            r=json.loads(f.readline())
        if r['epoch']==1:clocks.append((r['board_unix_ns'],int(p.stem)))
    return np.array(clocks,dtype=np.int64)

def frames(batch,cam,lo,hi):
    tab=index(batch,cam)
    l=max(0,tab[:,0].searchsorted(lo-11*MS,'right')-1)
    r=tab[:,0].searchsorted(hi,'right')
    records=[]
    for k in tab[l:r,1]:
        for f in segment(batch,cam,int(k)):
            ts=f['board_unix_ns']
            if f['epoch']!=1 or ts is None:continue
            tc=ts+11*MS
            if lo<=tc<=hi:
                require(f['v4l2_flags']==0x12001 and f['jpeg_markers'],'image metadata')
                records.append(dict(session=batch,camera=cam,segment=int(k),idx=f['idx'],seq=f['sequence'],
                  mono=f['v4l2_mono_ns'],board_ns=ts,t=tc,unc=f['clock_uncertainty_ns'],boot=f['boot_id'],
                  offset=f['offset_bytes'],length=f['length_bytes']))
    require(records and len({f['boot'] for f in records})==1,'board epoch')
    return records

def quality(rows):
    if max(r['unc'] for r in rows)>MS:return 'clock'
    if any(b['seq']!=a['seq']+1 or not 90*MS<=b['t']-a['t']<=110*MS for a,b in zip(rows,rows[1:])):return 'frames'
    return 'ok'

def decode(r):
    p=SESSIONS[r['session']]/'同步影像'/r['camera']/('%07d.mjpg'%r['segment'])
    require(p.resolve()==p,'link')
    with p.open('rb') as stream:
        stream.seek(r['offset'])
        b=stream.read(r['length'])
    require(len(b)==r['length'] and b[:2]==b'\xff\xd8' and b[-2:]==b'\xff\xd9','frame')
    r['sha256']=hashlib.sha256(b).hexdigest()
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    require(im.shape==(360,640),'size')
    return im

def fit(a,b,model):
    cam=a['camera']
    first,last=decode(a),decode(b)
    mask=np.zeros_like(first);mask[16:339,16:624]=255
    x=cv2.goodFeaturesToTrack(first,520,.005,5.,mask=mask,blockSize=5)
    if x is None:raise ValueError('empty')
    x=x.reshape(-1,2);y,ok,closure=track(first,last,x,0.)
    x=x[ok];y=y[ok]
    ij=(((x+y)*.5)//[80.,60.]).astype(int)
    cells=ij[:,0]+8*ij[:,1]
    count=np.zeros(48,dtype=int)
    take=[]
    for i,k in enumerate(cells):
        if count[k]<3:
            count[k]+=1;take.append(i)
    if len(take)<18 or np.any(np.ptp(x[take],0)<[180,70]):return dict(points=len(take),vision='few')
    p,q=x[take],y[take]
    angle=lambda u,v: np.degrees(inverse(u,v,cam,model[cam,'clock'],(b['t']-a['t'])*1e-6))[2]
    z=angle(p,q)
    halves=[]
    for side in [p[:,1]<180,p[:,1]>=180]:
        if side.sum()>=8:halves.append(angle(p[side],q[side]))
    return dict(points=len(p),vision='ok',optic=z,closure_px=np.median(closure[ok]),
       half_difference=abs(halves[0]-halves[1]) if len(halves)==2 else None)
