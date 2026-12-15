"""The crossing is a frozen world trajectory, never a function of the running camera."""
import numpy as np
import math
from s2r_jointpatrol import agent as prev
from s2r_jointpatrol.experiment import require,sha
from s2r_passage.occlude import _clear
from .context import HERE,load,write

def pose_at(old,current,cam):
    if cam==0:return current
    if cam!=1:raise ValueError('lens')
    p=.8*current+.2*old
    if old[3:]@current[3:]<0:p[3:]=.8*current[3:]-.2*old[3:]
    p[3:]/=np.linalg.norm(p[3:])
    return p

def marker(config,t):
    if not config or not -2000<=t-config['ms']<2000:return None
    offset=(t-config['ms'])*.0008
    return tuple(a+b*offset for a,b in zip(config['center'],config['lat']))

def schedule(scene,path):
    with np.load(path) as f:
        obs=f['observations'];cmd=f['command'];plant=f['plant']
    boxes=[[l-.16,b-.16,r+.16,u+.16,h] for l,b,r,u,h in scene['boxes']]
    for i in range(1800,len(cmd)-120,5):
        section=cmd[i-100:i+100]
        if np.min(section[:,0])<.14 or np.max(abs(section[:,2]))>.12:continue
        x,y,h=obs[i,2:5];sign=(-1)**int(scene['id'][1:])
        unit=[math.cos(h),math.sin(h)]
        center=[x-1.52*unit[0],y-1.52*unit[1]]
        event=dict(ms=i*20,center=center,lat=[-unit[1]*sign,unit[0]*sign],reference=sha(path))
        a,b=marker(event,i*20-2000),marker(event,i*20+1999.999)
        if not all(.16<v<limit-.16 for p in [a,b] for v,limit in zip(p,scene['size'])):continue
        if _clear(boxes,*a,b[0]-a[0],b[1]-a[1]) and _clear(boxes,x,y,center[0]-x,center[1]-y):
            return event
    raise ValueError('no eligible baseline '+scene['id'])

def generate():
    bank=load(prev.HERE/'地图.json')
    scenarios={}
    for row in prev.read('新图'):
        if row['kind']!='avoid_clear':continue
        s=row['site']
        path=prev.HERE/row['source']
        require(sha(path)==row['trace'],'reference trace')
        scenarios[s]=schedule(bank['maps'][s],path)
    require(len(scenarios)==32,'events')
    return dict(events=scenarios,maps=bank['maps'],prior=sha(prev.HERE/'地图.json'),device=False)

if __name__=='__main__':
    path=HERE/'场景.json'
    cfg=generate()
    if not path.exists():write(path,cfg)
    require(cfg==load(path),'world')
    print('MATCH',len(cfg['events']),min(e['ms'] for e in cfg['events'].values()),max(e['ms'] for e in cfg['events'].values()))
