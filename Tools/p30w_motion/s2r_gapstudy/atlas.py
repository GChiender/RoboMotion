"""A standalone offline atlas with the 532 archived footprints and simulated signals."""
import json,sys
from pathlib import Path
import numpy as np
from .review import read,folder,sha,require
from .trial import HERE

def render(base):
    m=read(base/'建模/场景.csv')
    geometry=json.loads((base/'建模/几何.json').read_text())
    by={r['site']:dict(r,**geometry[r['site']],runs={}) for r in m}
    later={r['site']:r for r in read(base/'调度/停稳.csv')}
    for name in ('前进','复核'):
        for r in read(base/('核验/'+name+'.csv')):
            s,k=r['site'],r['profile']
            file=folder(base,s,k)/r['source']
            require(sha(file)==r['trace'] and r['shape']==by[s]['shape'],'incorrect trace')
            with np.load(file) as z:
                a=z['plant'];c=z['command'];start=z['warm'][-1,:2]
            i=int(r['fault_ms'])//20
            path=np.vstack([start,a[:,:2]])
            v=np.linalg.norm(c[:,0:2],axis=1)
            move=np.linalg.norm(path[i:]-path[i],axis=1)*1000
            require(len(move)>=360 and len(c)==len(a) and i>=1,'stop duration')
            by[s]['runs'][k]=dict(ms=r['fault_ms'],quiet=r['quiet_ms'],zero=r['zero_ms'],
                 wait=round(float(r['reaction_ms']),3),travel=round(float(r['travel_mm']),2),
                 turn=round(float(r['yaw_deg']),2),vx=float(c[i-1,0]),w=float(c[i-1,2]),
                 provider=r['mode'],later=int(later[s]['later_2000']) if k=='drive' else 0,
                 path=path[:i+1:5].round(4).tolist()+[path[i].round(4).tolist()],
                 series=move[:351].round(3).tolist(),digest=r['trace'])
    require(len(by)==532 and sum(len(x['runs']) for x in by.values())==128,'coverage')
    data=json.dumps(by,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return Path(__file__).with_name('atlas.html').read_text().replace('__MAPS__',data)
if __name__=='__main__':
    f=HERE/'巡检地图.html';data=render(HERE)
    if sys.argv[1]=='build':
        with f.open('x') as d:d.write(data)
    require(f.read_text()==data,'viewer')
    print(sha(f))
