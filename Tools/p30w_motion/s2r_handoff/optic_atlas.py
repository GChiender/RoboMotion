"""Single-view phase retrieval. Only image hashes, timestamps and locked visual scales."""
import hashlib,json,sys
from pathlib import Path
import cv2
import numpy as np
from s2r_initial.optic import shift
from s2r_async.clock_tools import digest,dump,read,write,need,signed
from .optic_math import oriented,accept

RANGE={'D1':(4630,4796),'D2':(4803,5043)}
KEYS=np.arange(4572,4626)
CAMS=('video0','video2')

def norm(x):
    k=x.astype(np.float32)
    k-=np.mean(k,axis=-1,keepdims=True)
    return k/np.maximum(.01,np.linalg.norm(k,axis=-1,keepdims=True))

def small(z):return cv2.resize(z,(96,54),interpolation=cv2.INTER_AREA)
def descriptors(z):
    # Same central crop in each query. Search in a 17 x 5 neighbourhood in keyframes.
    u=np.lib.stride_tricks.sliding_window_view(small(z)[5:47,10:86],(38,60))
    return norm(u.reshape(85,-1))
def query(z):
    return norm(small(z)[7:45,18:78].ravel())

def locate(keys,S,z,angle,scale):
    ncc=(S@query(z)).reshape(len(KEYS),-1)
    scores=ncc.max(axis=1);top=np.argsort(-scores,kind='stable')[:3]
    candidates=[]
    for i in top:
        d,n=shift(keys[i],z)
        ok=accept(scores[i],n,d)
        # Visual-only coarse shift is preserved as a fallback observation, never considered supported.
        d0=-(int(ncc[i].argmax())%17-8)*320./96.
        dx=d if n>=4 and abs(d)<=36 else d0
        candidates.append(dict(key=int(KEYS[i]),score=float(scores[i]),coarse_px=d0,dx_px=d,n=n,
                               phase=oriented(angle[i],dx,scale),support=int(ok)))
    return max(candidates,key=lambda c:(c['support'],c['score']))

def compute(s,out,group):
    idx=read(signed(out.parent/'图像交付核对01','原片.csv'))
    prior=out.parent/'转向回环01'
    spec=json.loads(signed(prior,'视觉锁定.json').read_text())
    need(spec['reference']=='event 1 only','scale')
    base=read(signed(prior,'纯视觉长转.csv'))
    lo,hi=RANGE[group];records=[];refs=[]
    for cam in CAMS:
        rows=[r for r in idx if r['camera']==cam]
        flows=read(signed(prior,cam+'.csv'))
        scale=float(next(r['px_per_turn'] for r in base if r['camera']==cam and r['event']=='1'))
        def load(i):
            r=rows[i]
            with (s/cam/('%07d.mjpg'%int(r['segment']))).open('rb') as f:
                f.seek(int(r['offset']));b=f.read(int(r['length']))
            need(hashlib.sha256(b).hexdigest()==r['sha256'] and int(r['seq'])==int(flows[i]['sequence'])==i,'jpeg identity')
            need(r['board_ns']==flows[i]['board_ns'] and not flows[i]['fault'],'visual timeline')
            return cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        keys=list(map(load,KEYS))
        A=np.concatenate(list(map(descriptors,keys)))
        angle=np.cumsum([0]+[float(flows[n]['dx']) for n in KEYS[1:]])*360/scale
        for i,x in zip(KEYS,angle):
            refs.append(dict(camera=cam,seq=i,sha256=rows[i]['sha256'],phase=x,px_per_turn=scale))
        total=0.;last=None;support=0
        for i in range(lo,hi+1):
            image=load(i);r=rows[i]
            if last is not None:
                d,n=shift(last,image)
                need(n==int(flows[i]['n']) and abs(d-float(flows[i]['dx']))<1e-5,'independent dx')
                total+=d*360/scale
            last=image
            o=locate(keys,A,image,angle,scale)
            support+=o['support']
            records.append(dict(camera=cam,seq=i,board_ns=r['board_ns'],host_ns=r['host_ns'],sha256=r['sha256'],
                          flow=total,**o))
        print(group,cam,support,hi-lo+1,flush=True)
    if group=='D1':write(out/'首圈模板.csv',refs)
    else:need([str(x) for x in [q['sha256'] for q in refs]]==[r['sha256'] for r in read(out/'首圈模板.csv')],'atlas')
    write(out/(group+'视觉.csv'),records)

def main():
    s,out,group=map(str,sys.argv[1:]);out=Path(out)
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    compute(Path(s),out,group)
if __name__=='__main__':main()
