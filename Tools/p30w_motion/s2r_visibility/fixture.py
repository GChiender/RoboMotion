"""World side of the synthetic test. Only the rendered image goes to the observer."""
import math
from s2r_jointloop import sight
from .edges import quick

def config(site):
    i=int(site[1:])-301
    if site!=f'M{301+i}' or i not in range(32):
        raise ValueError('scene')
    kind='dark' if i<16 else ['gray','sudden','empty_mask','empty'][(i-16)//4]
    return dict(kind=kind,target=i<24,start=280+20*(i%5),side=1 if i%2==0 else -1,
                distance=1.05+.1*(i%4),width=18+6*(i%4),
                level=58 if kind=='gray' else 18+7*(i%4))

def cross(c,origin,age):
    t=age-c['start']
    if not c['target'] or origin is None or t<0 or 1440<=t<2540 or t>=3980:
        return None
    x,y,h=origin
    lateral=(t%2540-720)*.001*c['side']*(1 if t<1440 else -1)
    return (x+c['distance']*math.cos(h)-lateral*math.sin(h),
            y+c['distance']*math.sin(h)+lateral*math.cos(h))

def packets(c,variant,cache):
    def packet(origin,start,t,pose,old,cam,seed):
        age=t-4*cam-start if origin is not None else -1
        at=pose if not cam else (*[a+.8*(b-a) for a,b in zip(old[:2],pose[:2])],
                                  old[2]+.8*math.remainder(pose[2]-old[2],2*math.pi))
        dark=c['target'] and 600<=age<1000
        image=sight.image(at,cross(c,origin,age),cam,dark)
        if not cam and 0<=age<c['start']+120 and c['kind'] in ('dark','gray','empty_mask'):
            x=0 if c['side']<0 else image.width-c['width']
            image.paste((c['level'],)*3,(x,0,x+c['width'],image.height))
        baseline=sight.interpret(image)
        code=quick(image,baseline) if variant=='mask' and t%100==0 else baseline
        if t%100==0 and origin is not None and t-start<=4600:
            cache.append((t,cam,baseline,code,image))
        return code,seed.randint(4,59),image
    return packet
