"""Offline render-only partial stale camera inputs to the original dynamic trial."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys

ARMS=(('K632',18),('K632',10),('K610',12),('K632',0),('K610',0))
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_newaisle/closed'


def arm(site,width):
    if type(width)!=int or (site,width) not in ARMS:raise ValueError('unregistered case')
    return ('right' if site=='K632' else 'left',width)


def inject(x,donor,side,width):
    if (x.shape!=(54,96,3) or donor.shape!=x.shape or donor.dtype!=np.uint8 or
            x.dtype!=np.uint8 or side not in ('left','right') or not 0<=width<96):
        raise ValueError('synthetic pixels')
    col=slice(0,width) if side=='left' else slice(96-width,96)
    y=x.copy()
    y[:,col]=donor[:,col]
    return y


class Fault:
    def __init__(self,reference,side,width):
        self.ref=reference
        self.side=side
        self.width=width
        self.front=0
        self.donor=None
    def frame(self,cam,raw):
        if cam==1:return raw
        if cam!=0:raise ValueError('camera')
        t=self.front*100
        self.front+=1
        if t<self.ref-3648:
            self.donor=raw
        elif t<self.ref+1440:
            if self.donor is None:raise ValueError('no history')
            return inject(raw,self.donor,self.side,self.width)
        return raw


@contextmanager
def synthetic(site,width):
    from s2r_lighting import scene
    from .texture_run import OLD
    from s2r_waitstation.scene import load
    d=load(OLD/site/'单穿/设计.json')
    b,s,k=d['jobs'][0][:3]
    if s!=site or d['device'] is not False:raise ValueError('no device')
    ref=d['cases'][b]['cfg']['conditions'][k][s]['reference']
    side,_=arm(site,width)
    original=scene.Room.frame
    def capture(self,q,cam,point=None):
        if not hasattr(self,'_test_strip'):self._test_strip=Fault(ref,side,width)
        return self._test_strip.frame(cam,original(self,q,cam,point))
    with patch.object(scene.Room,'frame',capture):
        yield


def execute(root,site,width):
    from s2r_waitstation import scene
    dest=root/(site+'_'+str(width))
    if dest.exists():raise FileExistsError(dest)
    with synthetic(site,width):
        scene.single(dest,'ok',site)


if __name__=='__main__':execute(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
