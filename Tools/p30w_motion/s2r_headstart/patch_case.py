"""In-memory footage variants. Never issue motion requests or alter logged alarms."""
import numpy as np
from .patch import signals,windows,motion,review
from .patch_jpeg import signature,compatibility,decode,packet

KINDS=('clean','held','upper','center','ordered','random','ordered_live','random_live','combined')
NEGATIVE=('clean','ordered_live','random_live')
ORDER=(61,68,74,79,83,87,91,95)
PATHS=('local','recode','packet','rgb','rgb_moving','packet_moving','all_cues','moving_cues')

def region(x,kind):
    y=x.copy()
    if kind=='upper':y[:,:40]=x[0,:40]
    elif kind=='center':y[:,20:33,36:60]=x[0,20:33,36:60]
    else:raise ValueError('region')
    return y

def entries(x,kind,q):
    if kind=='clean':return x,[]
    if kind=='held':return np.repeat(x[:1],len(x),axis=0),[]
    if kind in ('upper','center'):return region(x,kind),[]
    if kind=='combined':src=region(x,'upper')
    elif kind in ('ordered','random'):src=[x[0]]*8
    elif kind in ('ordered_live','random_live'):src=x
    else:raise ValueError('kind')
    quality=ORDER if kind.startswith('ordered') else q
    if len(src)!=8 or len(quality)!=8:raise ValueError('eight slots required')
    blobs=[packet(im,level) for im,level in zip(src,quality)]
    return np.stack([decode(b) for b in blobs]),blobs

def balanced(labels):
    chosen=set()
    for k in ('moving','still'):
        keys=sorted(i for i in labels if labels[i]==k)
        chosen.update(keys[j] for j in np.linspace(0,len(keys)-1,min(8,len(keys)),dtype=int))
    return sorted(chosen)

def diagnose(x,r,blobs):
    if len(x)!=8 or len(r)!=len(x) or (blobs and len(blobs)!=len(r)):
        raise ValueError('missing frame')
    stats=signals(x)
    coeff=[signature(b) for b in blobs]
    cues=[];conflicts=[]
    for i in windows(r):
        s=i-3
        move=motion(r[s:i+1])
        compatible=False
        if coeff:
            compatible,n=compatibility(coeff[s:i+1])
            conflicts.append(n)
        local=stats['local'][s]
        recode=stats['recode'][s]
        rgb=bool(local or recode)
        cues.append((i,(local,recode,compatible,rgb,rgb and move,compatible and move,
                       rgb or compatible,(rgb or compatible) and move)))
    out={k:next((i for i,bits in cues if bits[j]),None) for j,k in enumerate(PATHS)}
    return dict(**out,valid_four_windows=len(cues),
            min_conflict=min(conflicts,default=None),max_conflict=max(conflicts,default=None),
            active_peak=int(stats['active'].max()),textured_peak=int(stats['textured'].max()),
            quiet_peak=int(stats['quiet'].max()))

def with_baseline(baseline,result):
    raw=result['rgb']
    return dict(original=baseline,**result,
                plus_rgb=review(baseline,raw),plus_packet=review(baseline,result['packet']),
                plus_moving=review(baseline,result['moving_cues']),
                plus_all=review(baseline,result['all_cues']))
