"""Self-contained route replay and turn evidence. No network or hardware IO."""
from pathlib import Path
import sys,json
import numpy as np
from .catalog import TREES
from s2r_horizon.tail import require,m,read,yaw


def payload(root):
    base=root/TREES[0]
    geos=m.load(root/TREES[3]/'任务/地图.json')
    out=[]
    for item in read(base/'调度复核.csv'):
        s=item['site'];site=geos[s];route=root/item['path']
        require(site['hash']==item['map_sha'] and m.sha(route)==item['trace'],'evidence chain')
        res=m.load(base/'调度'/s/'验收.json')
        with np.load(route) as z:
            xy=z['plant'][:,:2]
            require(len(xy)*20==int(item['end_ms']) and np.isfinite(xy).all(),'duration')
            seconds=np.unique(np.r_[np.arange(0,len(xy),25),len(xy)-1])
            samples=np.column_stack([(seconds+1)*.02,xy[seconds]]).round(3).tolist()
        out.append(dict(id=s,label=item['layout'],challenge=site['challenge'],family=site['family'],
            ok=int(item['strict']),reason=item['reason'],signed=int(item['signed']),tasks=int(item['tasks']),
            geometry=site['size'],points=site['points'],home=site['start'],walls=site['boxes'],curve=samples,
            ack=[a['ms']/1000 for a in res['acks']],photos=[[a['station'],a['ms']/1000,a['signed']] for a in res['photos']],
            alarm=res['summary']['review_ms'],trace=item['trace']))
    turns=[]
    for r in read(base/'分支/收尾.csv'):
        if r['method']!='predict':continue
        e=r['event']; k='e'+e+'_'
        with np.load(base/'分支'/(r['batch']+'.npz')) as z:
            def phase(q):
                angle=np.rad2deg(yaw(q))
                return (angle-angle[0]).round(4).tolist()
            tr={a:phase(z[k+a][:,[4,5,6,3]]) for a in ['predict','first','replay','hold']}
            tr['imu']=phase(z[k+'imu'][:,6:10])
            axes=[dict(name=a['axis'],rmse=round(float(a['rmse']),5)) for a in read(base/'分支/逐轴.csv')
                  if a['event']==e and a['ms']=='200' and a['method']=='predict']
            require(len(axes)==16,'axes')
            turns.append(dict(id=e,batch=r['batch'],axes=axes,series=tr,
                **{a:float(r[a]) for a in ('imu','visual','turn','sr9','from_ms','to_ms')}))
    require(len(out)==124 and len(turns)==4,'coverage')
    return dict(sites=sorted(out,key=lambda d:int(d['id'][1:])),turns=turns)


def write(root,out):
    data=json.dumps(payload(root),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with out.open('x',encoding='utf8') as f:f.write(Path(__file__).with_name('viewer.html').read_text().replace('__DATA__',data))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
