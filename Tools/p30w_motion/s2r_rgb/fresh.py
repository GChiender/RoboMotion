"""Strictly local V10 inference on the original 576 synchronized JPEG pairs."""
import bisect
from pathlib import Path
import json
import hashlib
import os
import sys
import time
import numpy as np

LAB=(Path.home() / 'Workspace/RoboDog/实验')
TAG='手动双向三圈_20261212T100859Z'
SOURCE=LAB/'P30W_运动采集'/TAG
RAW=LAB/'P30W_动作整理'/TAG
V=LAB/'P30W双RGB_20261211/v10'
CAMS=('video0','video2')
NPZ='3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'
MANIFEST='aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c'
LOCK='619ecdb92021c8b84277c5a13947f0ae43faf6515c73c2dd08fe69e1e024dc85'


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def anonymous(d):
    status=[q['status'] for q in d['occupancy']]
    require(len(status)==len(d['people']) and set(status)<=
            {'uncertain','near_in_lane','outside_near_lane'},'occupancy')
    return dict(people=len(status),near=status.count('near_in_lane'),uncertain=status.count('uncertain'),
                occupancy=status,alarm=bool(d['alarm']),alarm_reasons=d['alarm_reasons'],kind=d['kind'])


def check_pair(a,b):
    require((a['camera'],b['camera'])==CAMS and a['sequence']==b['sequence']
            and a['boot_id']==b['boot_id'] and abs(a['board_ns']-b['board_ns'])<=10_000_000,
            'unmatched cameras')
    return True


def indices(t,q,nearest):
    k=bisect.bisect_right(t,q)-1
    require(k>=0 and q-t[k]<=10_000_000,'missing causal IMU')
    if k+1<len(t) and t[k+1]-q<q-t[k]:j=k+1
    else:j=k
    require(nearest==j,'mistimed IMU')
    return j,k


def verified():
    lock=V/'verified.json'
    require(digest(lock)==LOCK,'V10 fingerprint')
    for base,items in [(V,read(lock)['sha256']),(V.parent/'v9',read(V.parent/'v9/raw.json')['source'])]:
        for f,d in items.items():require(digest(base/f)==d,'frozen version mismatch '+f)
    weights=LAB.parent/'Tools/industrial_patrol/weights/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth'
    require(digest(weights)=='73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e',
            'RCNN fingerprint')
    require(digest(V.parent/'v7/B.pt')=='c270724618adb0e7e9a2c591933eec502226f19f6a7e71b3740a301f4a87c8c5',
            'head fingerprint')
    manifest=RAW/'原始文件.sha256'
    require(digest(manifest)==MANIFEST,'capture manifest')
    spec={k:d for d,k in [l.split('  ',1) for l in manifest.read_text().splitlines()]}
    path=RAW/'主操作段_原频率.npz'
    require(digest(path)==NPZ,'time alignment')
    npz=dict(np.load(path,allow_pickle=False))
    imu=npz['imu_board_ns'].tolist()
    require(np.diff(imu).min()>0,'imu clock')
    meta={}
    files={}
    for c in CAMS:
        rows={}
        for n in (8,9):
            for ext in ('mjpg','jsonl'):
                key=f'./同步影像/{c}/{n:07d}.{ext}'
                require(digest(SOURCE/key)==spec[key],'integrity '+key)
                files[key]=spec[key]
            for i,l in enumerate((SOURCE/key).read_text().splitlines()):
                m=json.loads(l)
                require(m['sequence'] not in rows,'repeated sequence')
                rows[m['sequence']]=(n,i,m)
        seq=npz[c+'_sequence'].tolist()
        require(seq==list(range(4473,5049)) and 0<np.diff(npz[c+'_board_ns']).min()
                and np.diff(npz[c+'_board_ns']).max()<=150_000_000,'clock')
        result=[]
        for ix,k in enumerate(seq):
            n,i,m=rows[k]
            clock=int(npz[c+'_board_ns'][ix])
            require(clock==m['board_unix_ns']==m['clock_offset_ns']+m['v4l2_mono_ns']
                    and m['jpeg_markers'] and m['epoch']==1,'video clock')
            j,causal=indices(imu,clock,int(npz[c+'_imu_index'][ix]))
            result.append(dict(camera=c,segment=n,idx=i,boot_id=m['boot_id'],offset_bytes=m['offset_bytes'],
                        length_bytes=m['length_bytes'],pts=m['v4l2_mono_ns']/1e9,
                        board_ns=clock,host_rx_mono_ns=m['host_rx_mono_ns'],sequence=k,imu_index=j,
                        causal_imu_index=causal,imu_minus_frame_ns=imu[j]-clock,
                        dequeue_age_ns=m['board_dequeue_mono_ns']-m['v4l2_mono_ns']))
        meta[c]=result
    pairs=list(zip(meta['video0'],meta['video2'],strict=True))
    for left,right in pairs:check_pair(left,right)
    require(len({r['boot_id'] for pair in pairs for r in pair})==1,'reboot')
    return pairs,files


def decode(pair):
    import cv2
    frames=[]
    for row in pair:
        p=SOURCE/'同步影像'/row['camera']/('%07d.mjpg'%row['segment'])
        with p.open('rb') as f:
            f.seek(row['offset_bytes'])
            jpeg=f.read(row['length_bytes'])
        require(len(jpeg)==row['length_bytes'] and jpeg.startswith(b'\xff\xd8') and jpeg.endswith(b'\xff\xd9'),
                'damaged JPEG')
        rgb=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR_RGB)
        require(rgb is not None and rgb.shape==(720,1280,3),'image format')
        m={k:row[k] for k in ('camera','segment','idx','boot_id','pts','sequence')}
        m['sha256']=hashlib.sha256(jpeg).hexdigest()
        frames.append((rgb,m))
    return frames


def run(where):
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):os.environ[k]='1'
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
            raise RuntimeError('offline replay only')
    sys.addaudithook(offline)
    pairs,files=verified()
    print('verified pairs',len(pairs),flush=True)
    sys.path.insert(0,str(V))
    from policy10 import Patrol10
    from overlap9 import overlap,build,cv2,torch
    require(torch.cuda.is_available(),'no GPU')
    cv2.setNumThreads(1)
    net=overlap(build(),[decode(p) for p in pairs[:2]])
    net.fresh()
    policy=Patrol10()
    print('ready',torch.cuda.get_device_name(),flush=True)
    start=time.perf_counter()
    rows=[]
    for i,pair in enumerate(pairs):
        t0=time.perf_counter()
        images=decode(pair)
        torch.cuda.synchronize()
        t1=time.perf_counter()
        obs=net.eval(images)
        pred=[policy.process(im,*x) for (im,_),x in zip(images,obs,strict=True)]
        torch.cuda.synchronize()
        t2=time.perf_counter()
        for row,(m,base,cue,regions),(ego,d) in zip(pair,obs,pred,strict=True):
            require(d['alarm'] or not base['alarm'],'dropped warning')
            compact={k:v for k,v in row.items() if k not in ('offset_bytes','length_bytes','boot_id')}
            rows.append(dict(**compact,sha256=m['sha256'],pair_ms=(t2-t1)*1000,decode_ms=(t1-t0)*1000,
                       fallback=bool(m['fallback']),ego_valid=bool(ego['valid']),**anonymous(d)))
        if i%80==0:print(i+1,round(t2-start,2),flush=True)
    require(len(rows)==1152,'incomplete')
    where.mkdir(parents=True,exist_ok=False)
    target=where/'frames.jsonl'
    with target.open('x') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    require([json.loads(l) for l in target.read_text().splitlines()]==rows,'readback')
    with (where/'run.json').open('x') as f:
        json.dump(dict(tag=TAG,files=files,manifest=MANIFEST,source_npz=NPZ,v10=LOCK,
              result_sha256=digest(target),script=digest(Path(__file__)),gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,opencv=cv2.__version__,python=sys.version.split()[0],steps=0,
              paired=len(pairs),human_labels=False),f,ensure_ascii=False,indent=2)
    print('saved',len(rows),digest(target))


if __name__=='__main__':run(Path(sys.argv[1]))
