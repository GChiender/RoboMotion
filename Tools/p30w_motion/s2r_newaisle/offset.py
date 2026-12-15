"""Post-hoc sensitivity. No effect on frozen geometry or ticket state."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
from . import trial as engine
from .design import require,sha

SITE='V721'
@contextmanager
def earlier():
    routine=engine.design
    def revised(site):
        require(site==SITE,'posthoc case')
        d,mode,x,y=routine(site)
        b,s,k=d['jobs'][0][:3]
        zone=d['cases'][b]
        cfg=zone['cfg']['conditions'][k][s]
        require(cfg['reference']==11847,'original clock')
        cfg['start']-=400
        cfg['reference']-=400
        from s2r_unseen.run import base
        require(base.ex.run.geometry(zone,s,k)[0],'crossing')
        d['posthoc']=dict(offset_ms=-400,version=sha(Path(__file__)),original=11847)
        return d,mode,x,y
    with patch.object(engine,'design',revised):yield

if __name__=='__main__':
    with earlier():engine.trial(Path(sys.argv[1]).resolve(),sys.argv[2],SITE)
