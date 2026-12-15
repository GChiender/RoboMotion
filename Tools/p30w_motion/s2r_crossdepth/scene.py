"""A single pre-registered geometric intervention. All decisions are offline."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys, math
import numpy as np
from s2r_newaisle import trial
from s2r_newaisle.design import HERE as PREVIOUS, ARMS, IDS, sha, load, require
from s2r_reentry import run, vision
from s2r_reentry.run import route
HERE=PREVIOUS.parents[1]/'task_p30w_s2r_crossdepth/main'
BASE='df3bd52ff9b0770dce27a9c4f0376e1e49913f8e51d8121ce2edf5d3f2568a53'
DIST=1.20
original=trial.design
previous_geometry=run.geometry

def geometry(d,s,k):
    cfg=d['cfg']
    c=cfg['conditions'][k][s]
    if not c['target'] or c['distance']==1.4:return previous_geometry(d,s,k)
    room=cfg['maps'][s]
    start=np.array(room['start'])
    motion=np.subtract(cfg['closures'][s]['legs'][0][0],start)
    f=motion/np.linalg.norm(motion)
    require(c['target'] and c['line_offset']==0 and c['side'] in (-1,1) and c['distance']==DIST
            and c['reference']==c['start']+c['at'] and np.allclose(c['anchor'],[*start,math.atan2(f[1],f[0])]),'track')
    cross=c['side']*np.array([-f[1],f[0]])
    center=start+DIST*f
    require(route.clear(room,tuple(center+.72*cross),tuple(center-3.*cross),.14),'blocked path '+s)
    return True,tuple(f)

class Depth(vision.Wide):
    def __init__(self,site,scene,view,height,forward):
        super().__init__(site,scene,view,height,forward)
        # cam_pos and the reference image have already been fixed in the parent.
        # center drives only the movable actor during snapshot().
        self.center[:2]=np.asarray(scene['start'])+DIST*np.asarray(forward)
        self.center[2]=(scene['size'][0]-self.center[0])*vision.GRADE

def design(site):
    require(sha(PREVIOUS.parent/'SHA256SUMS')==BASE,'previous generation')
    d,mode,x,y=original(site)
    b,s,k=d['jobs'][0][:3]
    zone=d['cases'][b]
    cfg=zone['cfg']['conditions'][k][s]
    require(site==s and cfg['distance']==1.4 and previous_geometry(zone,s,k)[0],'parent')
    cfg['distance']=DIST
    geometry(zone,s,k)
    d['crossdepth']=dict(original=1.4,now=DIST,source=sha(Path(__file__)),plan=sha(HERE/'plan.md'),parent=BASE)
    return d,mode,x,y

@contextmanager
def scope():
    with patch.object(trial,'design',design),patch.object(run,'geometry',geometry),patch.object(vision,'Wide',Depth):
        yield

if __name__=='__main__':
    with scope():trial.trial(Path(sys.argv[1]).resolve(),*sys.argv[2:])
