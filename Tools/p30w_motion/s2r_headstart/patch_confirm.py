"""Separate pre-registered six-image rule. Old four-image results remain immutable."""
import numpy as np
from .patch import rectangles,windows,motion
from .patch_jpeg import signature

def invariant(x):
    if x.shape!=(6,54,96,3) or x.dtype!=np.uint8:raise ValueError('six RGB frames')
    d=np.ptp(x,axis=0).max(axis=2)
    tile=d.reshape(1,18,3,16,6).max((2,4))
    r,g,b=x[0].astype(np.int32).transpose(2,0,1)
    y=(299*r+587*g+114*b).reshape(1,18,3,16,6)
    low=rectangles(y.min((2,4)),np.minimum)
    high=rectangles(y.max((2,4)),np.maximum)
    count=int(np.count_nonzero((high-low>=12000)&(rectangles(tile,np.maximum)==0)))
    return bool(count>=4 and 100*np.count_nonzero(d>=3)>=5184),count

def intersect(data):
    if len(data)!=6 or len(set(x[0] for x in data))!=1:raise ValueError('six comparable packets')
    if len(set(x[1] for x in data))==1:return False,False,None
    low=data[0][2].copy();high=data[0][3].copy()
    for x in data[1:]:
        np.maximum(low,x[2],out=low)
        np.minimum(high,x[3],out=high)
    valid=low<=high
    w,h,_,_,bw,bh=np.frombuffer(data[0][0],np.int32)[:6]
    whole=bool(valid.all())
    cells=valid[:bw*bh*64].reshape(bh,bw,64)[:h//8,:w//8].all(axis=-1)
    flawed=int(np.sum(~cells))
    region=bool(flawed>=4 and np.any(cells[:-1,:-1]&cells[1:,:-1]&cells[:-1,1:]&cells[1:,1:]))
    return whole,region,flawed

def strict(x,r,blobs):
    ok=windows(r[:6])==[3,4,5]
    basic,count=invariant(x[:6]) if ok else (False,None)
    repeated,region,bad=intersect([signature(b) for b in blobs[:6]]) if ok and blobs else (False,False,None)
    cue=bool(basic or repeated or region)
    moved=bool(ok and motion(r[:6]))
    return dict(complete=int(ok),static_detail=count,cross_blocks=bad,local=int(basic),
                whole=int(repeated),zone=int(region),cue=int(cue),moving=int(moved),
                flag=int(cue and moved),local_flag=int(basic and moved),
                packet_flag=int(repeated and moved),region_flag=int(region and moved))
