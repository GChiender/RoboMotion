"""Run the full matrix with an additional alignment veto inside the offline graph."""
import sys
from pathlib import Path
from unittest.mock import patch
from s2r_async import preflight
from . import experiment as exp,restart


def design():
    cfg,model=exp.design()
    cfg['changes'].update({p.name:exp.sha(p) for p in (Path(__file__),Path(restart.__file__),exp.HERE/'复核计划.md')})
    return cfg,model


def job(args):
    with patch.object(preflight,'Startup',restart.Reconfirm):return exp.job(args)


def launch(root,n,spec=None):
    cfg,model=design()
    with patch.object(exp.runs,'design',lambda:(cfg,model)),patch.object(exp.runs,'job',job):
        exp.runs.launch(root,n,[[*spec,'lookout']] if spec else None)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
