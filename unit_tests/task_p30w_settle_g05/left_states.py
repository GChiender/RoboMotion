"""Entry state readout. One continuing stop per prefix, with no synthetic reset."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, sys
from itertools import product
from measure import warm,ROOT,tl,rows
from native_return import Native
from core_v03.odometry import rolling
from review import key,check,BASE
from core_v03.controller import MID

def read(job):
    mu,n=job
    w=warm(mu,[],Native)
    for _ in range(n):w.step((0.,0.,1.3))
    out=[]
    for g in range(1,46):
        w.step((0.,0.,0.))
        c=w.controller
        vx,vy=rolling(w.gyro,w.down,w.q_sample,w.dq_sample)
        out.append(dict(mu=mu,n=n,g=g,wz=w.gyro[2],body=np.linalg.norm(w.gyro),tilt_rate=np.linalg.norm(w.gyro[:2]),pitch=w.gyro[1],roll=w.gyro[0],
          ux=w.down[0],uy=w.down[1],vx=vx,vy=vy,accepted=c.velocity[2],blend=c.blend,speed=np.hypot(vx,vy),
          angle=c.angle,phase=c.phase,elapsed=c.elapsed,origin=c.origin,quiet=c.quiet_frames))
    return out
def condition(label,r):
    if float(r['accepted'])>1e-8:return False
    s=float(r['body']);w=float(r['wz']);v=float(r['tilt_rate'])
    return dict(full=True,roll=v>MID/2,mid=w>MID,high=w>2*MID,moving=s>2*MID,swing=s>MID,active=float(r['blend'])>0,
           momentum=w>v and s>2*MID)[label]
if __name__=='__main__':
    path=ROOT/sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2]))as p:data=[r for group in p.map(read,product([.5,.7,.9],range(150,174)))for r in group]
    known={(float(r['mu']),int(r['n']),int(r['pause'])):r['status'] for r in rows(ROOT/'native_phase/expanded.csv')}
    for r in data:r['status']=known[r['mu'],r['n'],r['g']]
    tl.table(path,data)
    for tag in ['full','roll','mid','high','moving','swing','active','momentum']:
        a=[v for v in data if condition(tag,v)]
        print(tag,len(a),sum(r['status']!='ok'for r in a))
