"""Fixed post-projection beam loss trials. No cross-sensor angular pairings."""
from hashlib import sha256
import numpy as np
from .mask_live import FRONT

SETS={'C':(0.,0.),'F':(.40,0.),'L':(.40,.16),'R':(.40,-.16),'M':(.32,0.),'B':(-.40,0.)}
HEADS='CFLR'
VIEWS=('C','F','LR','FLR')

def classify(short,blocked,lost):
    h=short[None,:,:]&~(blocked|lost)
    occupied=np.any(h&np.roll(h,1,axis=-1),axis=(1,2))
    unknown=np.any((blocked|lost)&FRONT,axis=(1,2))
    return occupied,occupied|unknown

def fan(n):
    i=np.arange(360)
    return (i[None,:]-i[:,None])%360<n

def noise(seed,n,w):
    return np.random.default_rng(seed).random((n,w,360),dtype=np.float32)

def stress(site,model,results):
    """All baselines use the same random uniforms at increasing loss fractions."""
    seed=int(sha256(site.encode()).hexdigest()[:8],16)
    count=512
    u=noise(seed,count,len(HEADS))
    scenarios=[('nominal',np.zeros((1,len(HEADS),360),bool))]
    for p in (1,5,10,30,50,70,90):
        scenarios.append(('iid%02d'%p,u<p/100))
    for n in (4,8,16,32,64):
        scenarios.append(('arc%02d'%n,np.repeat(fan(n)[:,None,:],len(HEADS),axis=1)))
    scenarios.append(('surface',None))
    out=[]
    for view in VIEWS:
        indices=[HEADS.index(k) for k in view]
        for name,loss in scenarios:
            rec=dict(site=site,model=model,view=view,condition=name)
            for arm in ('range','clear'):
                frames=[results[k][arm] for k in view]
                short=np.stack([f.short for f in frames])
                hidden=np.stack([f.blocked for f in frames])[None,:,:]
                # Removal is in the simulated sensor only. Rules never receive object IDs.
                lost=(loss[:,indices,:] if loss is not None else
                      np.stack([results[k]['on_box'] for k in view])[None,:,:] if arm=='range'
                      else np.zeros_like(hidden))
                yes,strict=classify(short,hidden,lost)
                rec[arm]=int(yes.sum())
                rec[arm+'_strict']=int(strict.sum())
                rec[arm+'_three']=int((yes|gap_three(hidden|lost)).sum())
                rec['samples']=len(yes)
            out.append(rec)
    return out

def gap_three(invalid):
    front=invalid&FRONT
    return np.any(front&np.roll(front,1,axis=-1)&np.roll(front,2,axis=-1),axis=(1,2))
