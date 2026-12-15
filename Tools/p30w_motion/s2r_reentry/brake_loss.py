"""Post-hoc diagnostics for each binary regression. No trigger selection inside the simulation."""
from unittest.mock import patch
import numpy as np
from . import brake_score as score
from .brake import BASE,require,sha,load


def terminal(cmd,steps):
    require(cmd.shape==(len(steps),3) and np.isfinite(steps).all(),'step clock')
    return 1+int(steps[score.stop.final_zero(cmd)])


def detail(root,d,arms):
    a,b=arms
    require(a['mode']=='base' and b['mode']=='long' and a['passed'] and not b['passed'],'lost pair')
    site=b['site']
    scene=d['cfg']['maps'][site]
    path=root.parent/b['source']
    with np.load(path) as z:
        step=terminal(z['command'],z['observations'][:,1])
    task=load(path.with_name('review.json'))['tasks'][step-1]
    out=[]
    for parent,row in ((BASE,a),(root,b)):
        p=parent.parent/row['source']
        doc=load(p.with_name('review.json'))
        require(doc['tasks'][step-1]==task and sha(p)==row['trace'],'corresponding stop')
        mon=load(p.parent.parent/'monitor.json')
        changed=np.zeros(row['end_ms']//20,bool)
        if row['mode']=='long':
            raw=next(v for v in p.parents if v.name=='lookout')/(site+'-raw.npz')
            with np.load(p) as z,np.load(raw) as before:
                changed=(z['mit'][:,:12,0]!=before['leg'][160:]).any(1)
        with patch.dict(score.FOCUS,{site:(step,task[1])}):
            out.append(score.focus(p,scene,row,mon,row['mode'],changed))
    return out
