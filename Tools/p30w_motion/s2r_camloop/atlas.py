"""Generate a self-contained visual index from the actual logged states and receipts."""
from pathlib import Path
import sys,base64,json
import numpy as np
from .audit import csvrows,load,sha,require
from .timing import HERE,PROFILES

def render(src):
    bank=load(src/'新布局.json')['maps']
    def rows(name):return csvrows(src/'巡检'/(name+'.csv'))
    items={r['site']:dict(info=r,room=bank[r['site']],runs={},stops=[]) for r in rows('工单')}
    for z in rows('横穿'):items[z['site']]['zone']=z
    for row in rows('执行'):
        s,pr=row['site'],row['profile']
        p=src/'试验'/pr/'4/ok'/s/row['source']
        require(sha(p)==row['trace'],'wrong raw')
        with np.load(p) as data:
            q=data['plant']
            path=np.vstack([data['warm'][-1,:2],q[9::10,:2],q[-1,:2]])
            ob=data['observations'][:900]
            y=data['command'][:900,2]
        items[s]['runs'][pr]=dict(row=row,xy=np.round(path,3).tolist(),age=np.round(ob[:,16],2).tolist(),
                                   yaw=np.round(y,3).tolist())
    for r in rows('到站'):
        item=items[r['site']]
        p=src/'试验'/r['profile']/'4/ok'/r['site']/item['runs'][r['profile']]['row']['source']
        f=p.with_name('station'+r['station']+'.png')
        require(sha(f)==r['photo'],'changed photo')
        item['stops'].append(dict(id=r['station'],mm=round(float(r['mm']),1),
               photo=base64.b64encode(f.read_bytes()).decode('ascii')))
    require(len(items)==32 and all(list(z['runs'])==list(PROFILES) and len(z['stops'])==3 for z in items.values()),'matrix')
    pages=json.dumps(items,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return Path(__file__).with_name('timing.html').read_text().replace('__ITEMS__',pages)
if __name__=='__main__':
    page=render(HERE);f=HERE/'巡检地图.html'
    if sys.argv[1]=='build':
        with f.open('x') as h:h.write(page)
    require(page==f.read_text(),'changed atlas')
    print('MATCH 96',sha(f))
