"""World time and projection. Delayed samples are the only channel into the patrol policy."""
from math import remainder,pi
from hashlib import sha256
from s2r_jointloop import sight
from s2r_visibility import edges
from s2r_impact.scene import cross
from .observe import classify

MS=10400
CASES=('reference','early','slit','late','after','wall','fringe','clear','texture')
ARMS=('sector','lookout')

def fixture(base,site,name):
    if name not in CASES:raise ValueError('case')
    seed=sha256(('blind-v1-'+site).encode()).digest()
    n=int(site[1:])-411
    if not 0<=n<8:raise ValueError('site')
    start=base['start'] if name=='reference' else 97+2*seed[0]
    if name=='after': start=5207+2*seed[1]-base['at']
    appearance=base['at']+start
    shade=265+seed[2]//3
    lift=1525+3*seed[3]
    if name=='late':shade=appearance-83+seed[4];lift=shade+971
    if name in ('clear','fringe','reference'):shade=lift=-1
    kind='fringe' if name=='fringe' else 'sudden' if name in CASES[:5] else 'empty'
    return dict(base,kind=kind,condition=name,start=start,target=kind=='sudden',
        distance=(.65,.68,.71,.74)[n%4] if name=='reference' else .651+seed[5]*.00036,
        shade=shade,lift=lift,slit=name=='slit',width=6 if name=='texture' else 14+seed[6]%19,
        tone=66+seed[7]%85)

def cover(c,t):
    return c['shade']<=t<c['lift'] and not(c['slit'] and 800<=t<900)

def screen(c,t,im):
    if not cover(c,t):return
    x=0 if c['side']<0 else 96-c['width']
    for col in range(x,x+c['width']):
        a=c['tone']+(col%4)*4
        im.paste((a,a+3,a-4),(col,0,col+1,54))

def hidden(c,t,pose,point):
    if point is None or not cover(c,t):return False
    a,b=sight.coords(pose,point)
    return a>.30 and -c['side']*b*sight.F>=(48-c['width'])*(a-.30)

def packets(c,arm,cache):
    if arm not in ARMS:raise ValueError('arm')
    gate=classify if arm=='lookout' else edges.quick
    def packet(origin,start,t,pose,old,cam,seed):
        stamp=t-4*cam
        age=stamp-start if origin is not None else -9999
        at=pose if not cam else (*[a+.8*(b-a) for a,b in zip(old[:2],pose[:2])],
                                  old[2]+.8*remainder(pose[2]-old[2],2*pi))
        dark=c['condition']=='reference' and 600<=age<1000
        im=sight.image(at,cross(c,origin,age),cam,dark)
        screen(c,stamp,im)
        raw=sight.interpret(im)
        code=gate(im,raw) if t%100==0 else raw
        if t%100==0 and 0<=t<=MS:cache.append((t,cam,raw,code,im))
        return code,seed.randint(4,59),im
    return packet
