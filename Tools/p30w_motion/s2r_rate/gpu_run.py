"""Plan A1 B1 B2 A2, changing only two in-memory static graphs on treatment."""
from pathlib import Path
from unittest.mock import patch
from time import monotonic_ns
import json
import sys
from s2r_linkbudget import speed_run
from .gpu import capture

ref=speed_run.ref
ORIGINAL=ref.split
BUILD=ref.camera.setup


def run(dest):
    import torch
    from copy import copy
    torch.manual_seed(191)
    trials={}
    def setup(vision):
        net,warm,meta=BUILD(vision)
        start=monotonic_ns()
        for field in ['main','aux']:
            original=getattr(net,field)
            m=copy(original)
            (m.graph,m.out,m.mod),trials[field]=capture(original)
            setattr(net,'trial_'+field,m)
        torch.cuda.synchronize()
        trials['extra_setup_ns']=monotonic_ns()-start
        return net,warm,meta

    def substitute(net,*args):
        m=copy(net)
        m.main=net.trial_main
        m.aux=net.trial_aux
        return ORIGINAL(m,*args)

    with patch.object(ref.camera,'setup',setup),patch.object(speed_run,'candidate',substitute):
        speed_run.run(dest)
    trials['sources']={p.name:ref.digest(p) for p in [Path(__file__).with_name(k)
        for k in ('gpu.py','gpu_grid.py','gpu_run.py')]}
    with (dest/'计算图.json').open('x') as fd:
        json.dump(trials,fd,indent=2,allow_nan=False)
if __name__=='__main__':
    run(Path(sys.argv[1]))
