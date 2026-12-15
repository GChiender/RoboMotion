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
        radius=(a+b)*EPS/(2*RADIUS)
        return mid-radius,mid+radius
    return bound(*ranges[:2],center[0]),bound(*ranges[2:],center[1])


class Cross:
    def __init__(self,center):
        self.center=center

    def step(self,t,xy,packet):
        return None
