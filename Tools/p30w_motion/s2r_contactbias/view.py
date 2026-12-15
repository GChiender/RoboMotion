"""Portable page. Read the sealed runs plus the scene definitions pinned at dispatch."""
import json,sys,base64
import numpy as np
from .source import *
from .patrol import original
def render(root):
    data={};rooms={}
    baseline=json.loads((root/'停车/计划.json').read_text())['base']
    for f in (original.src.MAPS/'几何.json',original.src.MAPS/'预案.json'):
        require(sha(f)==baseline['files'][f.name],'unverified layout')
    for site,arm,_,_,(meta,scene,config),_ in original.panel():
        if arm!='normal':continue
        folder=root/'低障/clear/normal'/(site+'_stable')
        d=json.loads((folder/'log.json').read_text())
        require(d['outcome']=='complete' and len(d['visits'])==3 and d['receipts'][-1]['step']['skill']=='return_home','route')
        with np.load(folder/'trace.npz') as z:x=z['state']
        plan=d['plans'][0]
        frames=[dict(k=r['station'],ms=r['ms'],word=r['result'],img=base64.b64encode((folder/('station%d.png'%r['station'])).read_bytes()).decode()) for r in d['visits']]
        rooms[site]=dict(label=meta['label'],size=scene['size'],boxes=scene['boxes'],extra=config['detour']['extra'],
            path=x[::10,:2].round(4).tolist(),legs=plan['legs'],frames=frames,ms=d['ms'],distance=plan['distance'])
    for label in ['停车','测距','低障']:
        for r in read(root/('复核' if label=='停车' else label)/('工单.csv' if label=='停车' else '制动.csv')):
            site=r['site'];kind=r['case'] if label=='停车' else ('high' if label=='测距' else 'low')
            file=root/label/r['case']/'normal'/(site+'_stable')/'trace.npz'
            with np.load(file) as z:
                x,c=z['state'],z['control']
            i=int(r['prefix'])
            take=slice(i,i+91)
            length=lambda v:np.linalg.norm(v,axis=1)
            s=np.column_stack((c[take,0]-c[i,0],length(c[take,2:4]),length(x[take,7:9]),1000*length(x[take,:2]-x[i,:2]),x[take,12]))
            require(len(s)==91 and (np.diff(s[:,0])==20).all(),'timing')
            data[site+kind]=dict(r,s=s.round(6).tolist(),pose=x[i,[0,1,-1]].tolist(),at=i//10)
    groups=[r for r in read(root/'缩放/分组.csv') if r['arm'] in ('quarter','half','three','att','gap120','half_pose','half_velocity')]
    payload=json.dumps(dict(runs=data,groups=groups,rooms=rooms),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    return Path(__file__).with_name('viewer.html').read_text().replace('DATA_HERE',payload)
if __name__=='__main__':
    f=Path(sys.argv[1])/'轮缘与观测.html'
    text=render(f.parent)
    if not f.exists():
        with f.open('x') as fd:fd.write(text)
    require(f.read_text()==text,'changed')
    print(f)
