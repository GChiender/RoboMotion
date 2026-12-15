"""Read-only hints. The original veto is an independent input, never canceled here."""
import numpy as np

def four(values,op):
    return op(op(values[:-3],values[1:-2]),op(values[2:-1],values[3:]))

def rectangles(cells,op):
    col=op(cells[:,:,:-1],cells[:,:,1:])
    return op(op(col[:,:-2],col[:,1:-1]),col[:,2:])

def signals(rgb):
    if rgb.ndim!=4 or rgb.shape[1:]!=(54,96,3) or len(rgb)<4 or rgb.dtype!=np.uint8:
        raise ValueError('need at least four 96x54 RGB images')
    n=len(rgb)-3
    difference=four(rgb,np.maximum)-four(rgb,np.minimum)
    changed=np.maximum(np.maximum(difference[...,0],difference[...,1]),difference[...,2])
    # Exact equality in the 6 x 3 grid cells, then slide a 2 x 3 rectangle.
    tile=np.max(changed.reshape(n,18,3,16,6),axis=(2,4))
    constant=rectangles(tile,np.maximum)==0
    r,g,b=rgb.astype(np.int32).transpose(3,0,1,2)
    y=299*r+587*g+114*b
    first=y[:-3].reshape(n,18,3,16,6)
    low=rectangles(first.min(axis=(2,4)),np.minimum)
    high=rectangles(first.max(axis=(2,4)),np.maximum)
    textured=(constant & (high-low>=12000)).sum(axis=(1,2))
    # Fixed-point luminance avoids accidental differences at the threshold.
    dc=y[:,:48].reshape(len(rgb),6,8,12,8).sum((2,4),dtype=np.int32)
    quiet=((four(dc,np.maximum)-four(dc,np.minimum))<=128000).sum((1,2))
    active=(changed>=3).sum((1,2))
    return dict(local=(textured>0)&(100*active>=4*5184),
                recode=(10*quiet>=9*72)&(100*active>=15*5184),
                still=(tile==0).sum((1,2)),textured=textured,quiet=quiet,active=active)

def windows(records):
    good=0;ok=[]
    for i,(a,b) in enumerate(zip(records,records[1:]),1):
        valid=b[1]==a[1]+1 and 0<b[0]-a[0]<150 and 0<b[2]-a[2]<150
        good=good+1 if valid else 0
        if good>=3:ok.append(i)
    return ok

def displacement(records):
    delta=records[-1]-records[0]
    return bool(np.hypot(delta[3],delta[4])>.01*delta[2]/1000 or abs(delta[5])>.05*delta[2]/1000)

def motion(records):
    return bool(records[-1,7] and displacement(records))

def classes(records):
    if len(records)<4 or len(windows(records))!=len(records)-3:return 'gap'
    if np.all(records[:,7]==1) and displacement(records):return 'moving'
    if not np.any(records[:,7]) and not displacement(records):return 'still'
    return 'mixed'

def review(*flags):
    return min((v for v in flags if v is not None),default=None)
