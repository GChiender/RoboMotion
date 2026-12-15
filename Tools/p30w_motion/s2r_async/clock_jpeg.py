"""Verify raw byte boundaries, JPEG and pixel novelty independently. No new images written."""
from .clock_tools import *
import cv2
import numpy as np

def run():
    s,out,old=paths()
    cv2.setNumThreads(1)
    by={(r['camera'],r['seq']):r for r in lines(signed(old,'frames.jsonl'))}
    data=[];source={};boot=set()
    for cam in ['video0','video2']:
        count=0;prior=None
        for index in sorted((s/cam).glob('[0-9]*.jsonl')):
            p=index.with_suffix('.mjpg')
            for path in (index,p):source[str(path.relative_to(s))]=digest(path)
            with p.open('rb') as f:
                for j,row in enumerate(lines(index)):
                    ref=by[(cam,count)]
                    size=row['length_bytes'];off=f.tell()
                    need((row['sequence'],off,int(index.stem),j)==(count,row['offset_bytes'],ref['segment'],ref['idx']),'order')
                    boot.add(row['boot_id'])
                    v=row['v4l2_mono_ns'];b=row['board_unix_ns'];dq=row['board_dequeue_mono_ns']
                    need((v,b,dq-v,row['host_rx_mono_ns'],row['clock_uncertainty_ns'])==
                        tuple(ref[k] for k in ('v4l2_ns','board_ns','dequeue_ns','host_ns','uncertainty_ns')),'clocks')
                    need(b-v==row['clock_offset_ns'] and dq>v and row['epoch']==1,'conversion')
                    raw=f.read(size);h=hashlib.sha256(raw).hexdigest()
                    need(len(raw)==size and h==ref['sha256'] and raw[:2]==b'\xff\xd8' and raw.rfind(b'\xff\xd9')>=2,'jpeg')
                    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
                    need(img.shape==(720,1280),'pixels')
                    block=cv2.resize(img,(160,90),interpolation=cv2.INTER_AREA)
                    val=cv2.mean(cv2.absdiff(block,prior))[0] if prior is not None else ''
                    prior=block
                    data.append(dict(camera=cam,seq=count,segment=int(index.stem),idx=j,offset=off,length=size,
                        sha256=h,gray_sha256=hashlib.sha256(img).hexdigest(),mean_y=cv2.mean(img)[0],
                        adjacent_mae=val,flags=row['v4l2_flags'],origin=kind(row['v4l2_flags']),raw_ns=v,
                        dequeue_ns=dq,board_ns=b,conversion_ns=row['clock_uncertainty_ns'],host_ns=row['host_rx_mono_ns']))
                    count+=1
                need(f.read(1)==b'','unindexed jpeg')
            print(cam,int(index.stem),count,flush=True)
        need(count==5301,'coverage')
    need(len(boot)==1 and len(data)==len(by),'different boot')
    write(out/'原片.csv',data)
    dump(out/'原片散列.json',source)
    print('grayscale distinct',len(set(r['gray_sha256'] for r in data)),cv2.__version__)
if __name__=='__main__':run()
