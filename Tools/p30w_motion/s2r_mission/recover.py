"""Four virtual slant ranges. Decisions consume only delivered ranges and map odometry."""
import math
from hashlib import blake2b
from s2r_provenance.reference import Source

RADIUS=12.
HEIGHT=6.
EPS=0.00005
HOST_NS=1_000_000
UNCERTAIN=250_000
# 0.25 ms alignment, 0.5 m/s per coordinate, plus nearest micrometre rounding.
COORD=0.5*UNCERTAIN*1.e-9+0.0000005+1.e-10


def ideal(pose,center):
    x,y,z=pose[0]-center[0],pose[1]-center[1],pose[2]-HEIGHT
    return (math.hypot(x+RADIUS,y,z),math.hypot(x-RADIUS,y,z),
            math.hypot(x,y+RADIUS,z),math.hypot(x,y-RADIUS,z))


def measure(pose,center,seq,sample):
    """Generator only. Static bias <=30 um, random <=15 um, nearest 10 um."""
    rand=blake2b(str(seq).encode('ascii'),digest_size=4,person=b'recovery-v1').digest()
    signed=(30,-24,18,-27)
    distances=ideal(pose,center)
    raw=[round(v+1e-6*(b+15*(2*byte/255-1)),5) for v,b,byte in zip(distances,signed,rand)]
    return dict(stream='slant',epoch='lab-v1',seq=seq,sample=sample,generated=sample+10,
                received=sample+40,error_ns=UNCERTAIN,ranges=raw)


def solve(ranges,center):
    def bound(a,b,ref):
        mid=ref+(a*a-b*b)/(4*RADIUS)
        radius=(a+b)*EPS/(2*RADIUS)+1.e-10
        return mid-radius,mid+radius
    return bound(*ranges[:2],center[0]),bound(*ranges[2:],center[1])


class Cross:
    def __init__(self,center):
        if len(center)!=2 or not all(math.isfinite(v) for v in center):
            raise ValueError("calibration")
        self.center=tuple(center)

        self.clock=Source()
        self.history={}
        self.last=self.first=self.fault=None
        self.lo=[-math.inf]*2
        self.hi=[math.inf]*2
        self.margin=None

    def step(self,t,xy,packet):
        if not self.fault:
            self.fault=self._check(t,xy,packet)
        return self.fault

    def _check(self,t,xy,p):
        if type(t)!=int or (self.last is not None and t!=self.last+20):
            return 'host_tick'
        if self.first is None:
            self.first=t
        self.last=t
        if not isinstance(xy,(list,tuple)) or len(xy)!=2 or not all(
                type(v) in (float,int) and abs(v)<1000 for v in xy):
            return 'odometry'
        self.history[t]=tuple(xy)
        self.history.pop(t-60,None)
        if t-self.first<40:
            return 'early' if p is not None else None
        if not isinstance(p,dict):
            return 'missing'
        if p.get('stream')!='slant' or p.get('epoch')!='lab-v1':
            return 'identity'
        if not all(type(p.get(k))==int for k in ('seq','sample','generated','received','error_ns')):
            return 'clock'
        sample=p['sample']
        cause=self.clock.step(t*HOST_NS,p['seq'],sample*HOST_NS,p['generated']*HOST_NS,
                              p['received']*HOST_NS,p['error_ns'])
        if cause:
            return cause
        if (sample+40!=t or p['received']!=t or p['generated']!=sample+10 or
                p['error_ns']!=UNCERTAIN or p['seq']!=(sample-self.first)//20):
            return 'schedule'
        r=p.get('ranges')
        if not isinstance(r,(list,tuple)) or len(r)!=4 or not all(
                type(v) in (float,int) and EPS<v<100 for v in r):
            return 'ranges'
        # Symmetric opposite anchors imply equal sums of squares for the two pairs.
        a,b,c,d=r
        for x,y in ((a,b),(c,d)):
            if x+y<2*(RADIUS-EPS) or abs(x-y)>2*(RADIUS+EPS):
                return 'geometry'
        if abs(a*a+b*b-c*c-d*d)>2*EPS*sum(r)+4*EPS*EPS+1e-10:
            return 'geometry'
        previous=self.history[sample]
        for axis,(lower,upper) in enumerate(solve(r,self.center)):
            self.lo[axis]=max(self.lo[axis],lower-previous[axis]-COORD)
            self.hi[axis]=min(self.hi[axis],upper-previous[axis]+COORD)
        self.margin=min(b-a for a,b in zip(self.lo,self.hi))
        if self.margin<0:
            return 'disagreement'
