"""Render two traces at matched command ticks. No interpolation or extrapolation."""
from pathlib import Path
import json,sys,math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_earlystop.grade import read
from .context import HERE
from .run import sha,require,GROUPS

def slice_route(q,c,start):
    if start is None:return []
    if start<1000 or start%20 or q.shape!=(len(c)+1,7) or start>=20*len(c):
        raise ValueError('unaligned route')
    result=[]
    for t in range(start-1000,len(c)*20,200):
        idx=t//20
        x,y,z,a,b,j,d=q[idx]
        f=1.-2.*(j*j+d*d)
        g=2.*(a*d+b*j)
        yaw=math.atan2(g,f)
        xx=x-.44*f+.24*(b*d+a*j)
        yy=y-.44*g+.24*(j*d-a*b)
        result.append([t-start,*[round(float(v),5) for v in (x,y,yaw,xx,yy,*c[idx])]])
    return result

def gather(args):
    base,g,row=args
    file=base/row['source']
    require(file.resolve()==file and file.is_relative_to(base/g) and sha(file)==row['trace'],'route hash')
    start=int(row['switch_ms']) if row['switch_ms'] else None
    with np.load(file,allow_pickle=False) as z:
        q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
        points=slice_route(q,z['command'],start)
    require(bool(points)==bool(start) and (not points or points[-1][0]+start<int(row['end_ms'])),'length')
    return dict(site=row['site'],group=g,start=start,points=points,reason=row['reason'],trace=row['trace'],
        lens=float(row['rear_lens_m']) if row['rear_lens_m'] else None,
        **{k:int(row[k]) for k in ['qualified','complete','extra','wait_ms','terminal','end_ms','panels','unknown','prefix_ms']})

def rows(root):
    args=[]
    for base in (root,root/'改线'):
        for g in GROUPS:
            args.extend((base,g,r) for r in read(base/'核验'/(g+'.csv')))
    with ProcessPoolExecutor(5) as p:items=list(p.map(gather,args))
    require(len(items)==192,'count')
    return [dict(before=a,after=b) for a,b in zip(items[:96],items[96:],strict=True)]

def render(data):
    require(len(data)>0,'empty')
    for r in data:
        a=r['before'];b=r['after']
        require(a['site']==b['site'] and a['group']==b['group'] and a['start']==b['start'],'matched')
        require(b['start'] is None or b['prefix_ms']>=b['start'],'noncausal prefix')
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return Path(__file__).with_name('routes.html').read_text().replace('__DATA__',payload)
def publish(root):
    file=root/'返航轨迹.json'
    data=rows(root)
    with file.open('x') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    out=root/'返航对照.html'
    with out.open('x') as f:f.write(render(data))
    print('MATCH routes',len(data),sum(len(b['after']['points']) for b in data),sha(out))
if __name__=='__main__':publish(HERE)
