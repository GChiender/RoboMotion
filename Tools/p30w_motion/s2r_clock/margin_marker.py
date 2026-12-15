"""Ideal orthographic overhead imager with ordered marker centroids. Exploratory only."""
from collections import defaultdict
from pathlib import Path
import json,math,sys
import numpy as np
from .hold_replay import csv_read,need
from .hold_age import save
from .margin_replay import reflect


def snapshot(q,camera_deg,origin):
    # The receiver gets four quantized coordinates, not camera rotation or body state.
    w,x,y,z=q[3:7]
    f=1-2*(y*y+z*z),2*(x*y+w*z)
    c=math.cos(math.radians(camera_deg));s=math.sin(math.radians(camera_deg))
    out=[]
    for sign in (-1,1):
        a=q[0]-origin[0]+sign*.35*f[0]
        b=q[1]-origin[1]+sign*.35*f[1]
        for v in (c*a-s*b,s*a+c*b):
            out.append(round((512.+500*v)*8.)/8.)
    return tuple(out)


def extra(pixels,heading,assumed=False):
    if assumed is not True or type(pixels) is not tuple or len(pixels)!=4:return False
    if not all(math.isfinite(v) and 0<=v<1024 for v in pixels):return False
    a,b,x,y=pixels
    distance=math.hypot(x-a,y-b)
    if distance<300 or distance>351:return False
    pad=.05+math.degrees(math.asin(math.sqrt(2)*.125/distance))
    err=abs(math.degrees(math.remainder(math.atan2(y-b,x-a)-heading,math.tau)))
    return bool(err+pad<=5.)


def run(out,source,mode):
    old=csv_read(out/'双向逐拍.csv')
    cache={};stats=defaultdict(lambda:[0]*4);obs=[]
    for key in ('sr9','fit1'):
        name='P46_'+key+'_flat_clean'
        doc=json.loads((source/'natural'/name/'review.json').read_text())
        _,p,h,_=doc['tasks'][len(doc['replies'])]
        with np.load(source/'延续'/('natural_'+name+'.npz'),allow_pickle=False) as f:q=f['pose_rates']
        cache[key,0]=q,[*p,h]
        # P46 original map height is 12 metres.
        mirrored,_,goal=reflect(q,dict(size=[12.,12.],boxes=[]),[*p,h])
        cache[key,1]=mirrored,goal
    profiles={'aligned':0.,'negative':-.05,'positive':.05,'outside':.6,'covered':None}
    saved={}
    for row in old:
        model,mirror,t=row['model'],int(row['mirror']),int(row['elapsed_ms'])
        q,goal=cache[model,mirror]
        for name,angle in profiles.items():
            ix=model,mirror,t,name
            if ix not in saved:
                p=None if angle is None else snapshot(q[t//20],angle,goal[:2])
                result=extra(p,goal[2],True)
                need(not extra(p,goal[2]),'missing certificate')
                saved[ix]=result
                obs.append(dict(model=model,mirror=mirror,elapsed_ms=t,channel=name,
                       **dict(zip(('u0','v0','u1','v1'),p or (None,)*4)),hypothesis=int(result)))
            valid=int(row['valid']);ok=int(row['prior']) and saved[ix]
            z=stats[model,mirror,row['profile'],name]
            z[0]+=valid;z[1]+=1-valid;z[2]+=int(ok and not valid);z[3]+=int(valid and not ok)
    results=[dict(model=m,mirror=b,bias=k,camera=x,valid=s[0],invalid=s[1],fa=s[2],fr=s[3])
             for (m,b,k,x),s in stats.items()]
    save(out,'俯视观测.csv',obs,mode)
    save(out,'独立参照.csv',results,mode)
    print(mode,len(obs),len(results))
    for item in results:
        if item['model']=='fit1' and not item['mirror'] and item['bias'] in ('zero','plus06','plus10'):
            print(item['bias'],item['camera'],item['fa'],item['fr'])


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
