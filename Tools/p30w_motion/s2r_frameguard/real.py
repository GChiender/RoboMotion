"""Three consecutive complete pairs, independent lanes; no transport freshness inference."""
import numpy as np
import cv2


def hits(seq, same):
    seq=np.asarray(seq)
    same=np.asarray(same,dtype=bool)
    if same.shape[0]!=max(0,len(seq)-1):
        raise ValueError('one comparison per edge')
    out=np.zeros((len(seq),*same.shape[1:]),bool)
    valid=same & (np.diff(seq)==1).reshape((-1,)+(1,)*(same.ndim-1))
    out[2:]=valid[:-1]&valid[1:]
    return out


def motion(t,omega,wz,a,b):
    left=np.searchsorted(t,a,side='right')-1
    right=np.searchsorted(t,b)
    if left<0 or right>=len(t) or not a<b:
        return 'unknown'
    w=slice(left,right+1)
    if np.diff(t[w]).max()>10_000_000 or not np.isfinite(omega[w]).all():
        return 'unknown'
    if np.max(omega[w])<.05:
        return 'quiet'
    if np.max(wz[w])<-.5 or np.min(wz[w])>.5:
        return 'turn'
    if np.max(wz[w])<-.10 or np.min(wz[w])>.10:
        return 'yaw'
    return 'other'


def reduce(bgr):
    return cv2.cvtColor(cv2.resize(bgr,(96,54),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)


def decode(jpeg):
    source=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
    if source is None or source.shape!=(720,1280,3):
        raise ValueError('wrong image')
    return jpeg,source,reduce(source)


def delta(a,b):
    return (a[0]==b[0], np.array_equal(a[1],b[1]), np.array_equal(a[2],b[2]),
            cv2.norm(a[2],b[2],cv2.NORM_L1)/a[2].size)


def comment(jpeg,i):
    return b'\xff\xd8\xff\xfe\x00\x04'+i.to_bytes(2,'big')+jpeg[2:]


def simulated(donor,steps):
    """Adjacent metrics of a stale donor, first edge starts at original."""
    orig=decode(donor)
    header=delta(orig,decode(comment(donor,1)))
    q={}
    for quality in (70,85,95):
        ok,encoded=cv2.imencode('.jpg',orig[1],[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok:
            raise ValueError('encode')
        q[quality]=decode(encoded.tobytes())
    cloned=delta(orig,orig)
    loop=[orig]+[q[(70,85,95)[i%3]] for i in range(steps)]
    return {'copy':[cloned]*steps,
            'comment':[header]*steps,
            'Q85':[delta(orig,q[85])]+[cloned]*(steps-1),
            'Qcycle':[delta(a,b) for a,b in zip(loop,loop[1:])]}


RULES=('jpeg','pixel','rgb96','mad025','mad050','mad100')


def alarms(seq,metrics):
    small=metrics[:,:,3,None]<=np.array([.25,.5,1.])
    edges=np.concatenate((metrics[:,:,:3].astype(bool),small),axis=2)
    return hits(seq,edges)
