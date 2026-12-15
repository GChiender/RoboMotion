"""Only the map bank and per-site roster are new. One engine per process."""
from pathlib import Path
from contextlib import contextmanager
import sys
from unittest.mock import patch
from s2r_station import run,tour
from s2r_waitstation import scene
from s2r_impulse import routes
from s2r_driveclock import patrol
from .design import ARMS,BANK,HERE,IDS,load,require,sha,versions

def design(site):
    require(site in IDS,'not frozen')
    spec=run.plan('原路')
    spec['jobs']=[j for j in spec['jobs'] if j[1]==site]
    row,=[r for r in run.bank()['table'] if r['site']==site]
    mode=row['mode']
    require(mode in ('hybrid','gpt') and len(spec['jobs'])==1,'job count')
    spec['station']=dict(mode=mode,event='ok',offline=True,sources=versions())
    return spec,mode,None,None

@contextmanager
def scope():
    from .pin import DIGEST
    require(sha(BANK)==DIGEST,'bank drift')
    with patch.multiple(run,BANK=BANK,FROZEN=DIGEST,versions=versions),patch.object(scene,'SITES',IDS),\
        patch.dict(scene.base.SCHEDULE,{scene.DYNAMIC:IDS}),patch.object(tour,'design',design):
        yield

def trial(root,arm,site):
    require(arm in ARMS and site in IDS,'invalid case')
    path=root/arm
    require(not (path/'ok'/site).exists(),'already present')
    with scope():
        if arm=='0':scene.single(path,'ok',site)
        elif arm=='4':routes.trial(path,site)
        else:patrol.trial(path,site)
    print('DONE',arm,site,flush=True)

if __name__=='__main__':trial(Path(sys.argv[1]).resolve(),*sys.argv[2:])
