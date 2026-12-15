from functools import partial
from unittest.mock import patch
import sys
from pathlib import Path
from . import nose,experiment as ex
from .experiment import HERE,sha,require
def plan(group):
    return dict(ex.development('纠偏'),group=group,rate=nose.RATES[group],assist={p.name:sha(p) for p in
        (Path(nose.__file__),Path(__file__),HERE/'方向计划.md')})

def invoke(root,n,spec):
    require(spec['rate'] in nose.RATES.values(),'gain')
    with patch.object(ex.steer,'correct',partial(nose.assist,spec['rate'])):ex.invoke(root,n,spec)
if __name__=='__main__':
    p=Path(sys.argv[1]);invoke(p,int(sys.argv[2]),plan(p.name))
