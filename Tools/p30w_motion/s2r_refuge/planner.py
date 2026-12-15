"""Route selection sees static metric geometry only. World markers are constructed separately."""
from hashlib import sha256
from math import dist,isfinite
from patrol30 import route

SITES=tuple('R'+str(k) for k in range(501,533))
PAIRS=('clear','plus','minus')
EXTRA=('right','left')


def marked(scene,zone):
    width,height=scene['size']
    for box in [zone,*scene['boxes']]:
        a,b,c,d,h=box
        if not (all(type(x) in (int,float) and isfinite(x) for x in box) and
                0<=a<c<=width and 0<=b<d<=height and h>0):
            raise ValueError('invalid zone')
    if len(scene['points'])!=3:raise ValueError('three stations required')
    return dict(scene,boxes=scene['boxes']+[zone])


def allowed(scene,zone,legs):
    try:
        spec=marked(scene,zone)
        if len(legs)!=4 or sum(map(len,legs))+3>48:return False
        start=scene['start']
        for path,end in zip(legs,[*scene['points'],start],strict=True):
            if not path or len(end)!=2 or not dist(path[-1],end)<=1e-9:return False
            for p in path:
                if len(p)!=2 or not 0<dist(start,p)<=2.600000001 or not route.clear(spec,start,p):return False
                start=p
        return True
    except (TypeError,KeyError,ValueError,IndexError,OverflowError):return False


def select(scene,zone):
    try:
        legs=route.itinerary(marked(scene,zone))
        if not allowed(scene,zone,legs):raise ValueError('recheck')
    except (TypeError,ValueError,KeyError,IndexError,OverflowError) as e:
        return dict(status='REVIEW',cells=[],legs=None,reason='no_route' if str(e)=='no route' else 'invalid')
    return dict(status='SIMULATE',cells=[zone],legs=legs,reason='connected')


def world(site,key):
    if site not in SITES or key not in PAIRS+EXTRA:raise ValueError('unknown test')
    i=int.from_bytes(sha256(('refuge-first-v1/'+site).encode('ascii')).digest()[:4],'big')%2400
    target=key!='clear'
    return dict(anchor=[1.2,4.,0.],distance=1.4,at=1400,start=4600+i,side=1 if key in ('plus','right','clear') else -1,
                condition='matched' if target else 'clear',kind='sudden' if target else 'empty',target=target,
                shade=-1,lift=-1,slit=False,width=20,level=82,tone=115,line_offset=0.)
