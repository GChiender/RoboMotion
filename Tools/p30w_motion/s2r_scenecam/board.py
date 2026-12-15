"""Extract exact recorded pixel pairs and the older observation seen at each command tick."""
import sys,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from .context import HERE,load
from .run import sha,require,PRIOR,GROUPS

def png(arr):
    stream=io.BytesIO()
    Image.fromarray(arr).save(stream,format='PNG')
    return base64.b64encode(stream.getvalue()).decode()

def delta(rgb,start=0):
    if len(rgb)<=2*(start+1):return None
    out=[]
    for c in (0,1):
        frames=rgb[2*start+c::2]
        out.append(float(np.mean(np.any(frames[1:]!=frames[:-1],axis=(1,2,3)))))
    return out

def pair_samples(row,p,f,prior):
    with np.load(f) as z:rgb=z['rgb'];c=z['clock']
    with np.load(p) as z:
        poses=np.vstack((z['warm'][-1],z['plant'][:,:13]))
        ob=z['observations'];cmd=z['command']
    with np.load(p.parent.parent/'async.npz') as z:ready=z['capture'][6:,3].astype(float)/1e6
    n=len(ready)
    positions=poses[:,:2]
    flags=c[:,3].astype(int).reshape(-1,2)
    chosen=set(np.linspace(0,n-2,9).astype(int).tolist())
    for code in (1,2):
        indices=np.flatnonzero(np.any(flags==code,axis=1))
        if indices.size:
            a,b=map(int,(indices[0],indices[-1]))
            chosen.update([a-1,a,a+1,a+2,a+5,(a+b)//2,b,b+2])
    frames=[]
    for i in sorted(chosen):
        if i<0 or i*5>=len(ob):continue
        k=i*5
        v=ob[k]
        frames.append(dict(t=i*100,x=float(poses[k,0]),y=float(poses[k,1]),yaw=float(v[4]),
          front=png(rgb[2*i]),rear=png(rgb[2*i+1]),ready=float(ready[i]),permit=int(v[17]),
          cmd=cmd[k].tolist(),speed=float(np.hypot(*poses[k,7:9])),flags=flags[i].tolist(),
          seen_t=(int(v[15])-6)*100 if v[15]>=6 else None,seen_flags=v[13:15].astype(int).tolist()))
    old=None
    if prior:
        with np.load(prior) as z:old=delta(z['rgb'])
    report={k:row[k] for k in ['site','reason','complete','end_ms','trace','signed','steps']}
    return dict(**report,pairs=n,frames=frames,path=positions[::20].round(5).tolist()+[positions[-1].tolist()],
                old_change=old,change=delta(rgb),tail_change=delta(rgb,200),invalid=(flags==2).sum(axis=0).tolist(),alerts=(flags==1).sum(axis=0).tolist())

def data(root,g,item):
    b,s,k=item['episode'][:3]
    f=root/g/b/'medium'/k/'lookout/mask/alert'/(s+'-rgb.npz')
    p,=f.parent.glob('**/'+s+'_sr9_flat_clean/trace.npz')
    d=load(p.with_name('review.json'))
    rec=item['rec']['record']['record']
    require(sha(p)==rec['trace'] and sha(f)==rec['exposure'],'evidence')
    r=dict(site=s,reason=d['reason'],complete=int(d['reason']=='complete'),end_ms=d['events'][-1]['ms'],
           trace=sha(p),signed=sum(x['accepted'] for x in d['replies']),steps=len(d['tasks']))
    return dict(test=g,**pair_samples(r,p,f,PRIOR/'新图'/f.relative_to(root/g) if g!='后向' else None))

def _one(item):return data(*item)

def write_preview(root):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as pool:runs=list(pool.map(_one,[(root,g,r) for g in GROUPS for r in load(root/g/'回执.json')]))
    bank=load(HERE/'场景.json')['maps']
    maps={r['site']:bank[r['site']] for r in runs}
    with (root/'看板.json').open('x') as f:json.dump(dict(maps=maps,runs=runs),f,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    print('MATCH',len(runs),len(maps))
if __name__=='__main__':write_preview(Path(sys.argv[1]))
