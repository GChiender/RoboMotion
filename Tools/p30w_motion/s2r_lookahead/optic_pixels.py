"""Original JPEG evidence. No pictures, masks, point samples or boxes are emitted."""
from collections import deque
from pathlib import Path
import hashlib,sys
import cv2
import numpy as np
from .optic_gpu import VISION,alter,corpus,MODES
from s2r_rgb import fresh
from s2r_rgb.inputs import require,sha,jsonl,lines,write,V10

TIMES=VISION/'本台图像时序01'
FRAME_SHA='78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6'
FULL_SHA='d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca'


def stats(frame,prior=None):
    require(frame.shape==(720,1280,3) and frame.dtype==np.uint8,'shape')
    y=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
    small=cv2.resize(y,(160,90),interpolation=cv2.INTER_AREA)
    tr=cv2.resize(y,(640,360),interpolation=cv2.INTER_AREA)
    grad=float(cv2.absdiff(tr[:,1:],tr[:,:-1]).mean())
    avg=float(small.mean())
    center=float(small[:,60:100].std())
    change=None if prior is None else round(float(cv2.absdiff(small,prior).mean()),5)
    return dict(mean=round(avg,5),center_sd=round(center,5),edge=round(grad,5),change=change,
                obstructed=int(avg<=25 or center<=2)),small


def all_frames():
    require(sha(TIMES/'frames.jsonl')==FRAME_SHA and sha(TIMES/'full.jsonl')==FULL_SHA,'timing')
    frames=jsonl(TIMES/'frames.jsonl')
    full=jsonl(TIMES/'full.jsonl')
    require(len(frames)==10602 and len(full)==5301,'length')
    return frames,full


def measure(out):
    cv2.setNumThreads(1)
    frames,_=all_frames()
    manifest=fresh.RAW/'原始文件.sha256'
    require(sha(manifest)==fresh.MANIFEST,'archive manifest')
    spec={n:v for v,n in [l.split('  ',1) for l in manifest.read_text().splitlines()]}
    records=[]
    for side,cam in enumerate(fresh.CAMS):
        recent=deque(maxlen=20)
        previous=None
        for k in range(1,10):
            stem=f'./同步影像/{cam}/{k:07d}'
            for ext in ('.mjpg','.jsonl'):
                require(fresh.digest(fresh.SOURCE/(stem+ext))==spec[stem+ext],'raw source')
            with (fresh.SOURCE/(stem+'.mjpg')).open('rb') as fi:
                for idx,obj in enumerate(jsonl(fresh.SOURCE/(stem+'.jsonl'))):
                    seq=obj['sequence']
                    f=frames[2*seq+side]
                    require(obj['offset_bytes']==fi.tell() and f['camera']==cam and f['segment']==k
                            and f['idx']==idx and f['seq']==seq and obj['board_unix_ns']==f['board_ns']
                            and obj['host_rx_mono_ns']==f['host_ns'],'ID')
                    raw=fi.read(obj['length_bytes'])
                    digest=hashlib.sha256(raw).hexdigest()
                    require(digest==f['sha256'],'JPEG')
                    v,previous=stats(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR_RGB),previous)
                    records.append(dict(camera=cam,seq=seq,digest=digest,repeat=int(digest in recent),**v))
                    recent.append(digest)
        print(cam,'decoded',len(records),flush=True)
    require(len(records)==10602,'D images')
    lines(out/'画面特征.jsonl',records)
    sys.path.insert(0,str(V10.parent))
    from source import read
    batches,ann,_=corpus()
    c=[]
    for batch in batches:
        for q in batch['views']:
            if q['sha256'] not in ann:continue
            cam,segment,idx=(q[k] for k in ('camera','segment','idx'))
            x,m=read(cam,segment,idx)
            y,z=read(cam,segment,idx-20)
            require(m['sha256']==q['sha256'],'C images')
            for mode in MODES:
                v,_=stats(alter(x,mode,y))
                c.append(dict(sha256=m['sha256'],old_hash=z['sha256'],mode=mode,**v))
    lines(out/'压力特征.jsonl',c)
    write(out/'读取.json',dict(script=sha(Path(__file__)),manifest=fresh.MANIFEST,
         D=sha(out/'画面特征.jsonl'),C=sha(out/'压力特征.jsonl'),opencv=cv2.__version__))


if __name__=='__main__':measure(Path(sys.argv[1]))
