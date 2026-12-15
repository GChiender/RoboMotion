"""Summarise positions sampled from the physical plant, including the rejected runs."""
import base64,io,json,sys
import numpy as np
from PIL import Image
from pathlib import Path
from .run import MAIN,HERE,sha,load,base,require,write,rooms
from .rating import read,csv_out

def frame(x):
    f=io.BytesIO()
    Image.fromarray(x).save(f,format='PNG')
    return base64.b64encode(f.getvalue()).decode('ascii')

def trace(root,row):
    p=root/row['source']
    require(sha(p)==row['trace'],'changed path')
    with np.load(p) as z:
        pos=np.vstack((z['warm'][-1,:2],z['plant'][:,:2]))
        require((len(pos)-1)*20==int(row['end_ms']) and np.isfinite(pos).all(),'plant time')
        dist=float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum())
        # Keep exact control boundaries at 0.5 s intervals plus the actual last sample.
        ix=np.unique(np.r_[np.arange(0,len(pos),25),len(pos)-1])
        xy=[[int(i)*20,round(float(pos[i,0]),3),round(float(pos[i,1]),3)] for i in ix]
    result=dict(site=row['site'],scenario=Path(row['source']).parts[0],duration=int(row['end_ms']),metres=round(dist,3),
       passed=int(row['qualified']),panels=int(row['panels']),unknown=int(row['unknown']),restarts=int(row['restarts']),
       quiet=row.get('quiet_ms',''),provider=row['provider'],min_wall_m=round(float(row['wall_m']),4),reason=row['reason'],
       hash=row['trace'],path=xy)
    return result

def generate(dest,main=MAIN,det=HERE/'东廊'):
    data=rooms()
    entries={i:dict(m,events={}) for i,m in data['maps'].items()}
    actions=[];compare=[]
    for g in base.GROUPS:
        for root,group in [(main,actions),(det,compare)]:
            for r in read(root/'核验'/(g+'.csv')):
                v=trace(root,r)
                s=r['site'];require(v['scenario']==g,'group')
                group.append({k:x for k,x in v.items() if k!='path'})
                if root==main:
                    d=entries[s]['events']
                    require(g not in d,'duplicate')
                    d[g]=v
                    if v['unknown']:
                        f,=(root/g).rglob(s+'-rgb.npz')
                        with np.load(f) as z:
                            c=z['clock'];bad=np.flatnonzero(c[:,3]==2)
                            require(len(bad)==v['unknown'],'images')
                            v['stamp']=int(c[bad[0],0]);v['image']=frame(z['rgb'][bad[0]])
                else:entries[s]['events'][g]['alternate']=v
    require(len(actions)==96 and len(compare)==3,'count')
    csv_out(dest/'路径.csv',actions)
    csv_out(dest/'补测.csv',compare)
    csv_out(dest/'布局.csv',data['table'])
    obj=dict(maps=list(entries.values()),passed=sum(a['passed'] for a in actions),
            all_pass=sum(all(q['passed'] for q in r['events'].values()) for r in entries.values()))
    write(dest/'足迹.json',obj)
    return obj
def render(obj):
    raw=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return Path(__file__).with_name('view.html').read_text().replace('@@RECORD@@',raw.replace('<',r'\u003c'))
if __name__=='__main__':
    if sys.argv[1]=='make':generate(MAIN/'核验')
    else:
        obj=load(MAIN/'核验/足迹.json')
        with (HERE/'陌生地图.html').open('x') as f:f.write(render(obj))
