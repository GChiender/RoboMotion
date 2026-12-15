"""Separate pressure arm. Same simulator, gate and person trigger. Only strip origin is shifted."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
from . import ground as g,ground_score as score


def mu(x):return .24 if 1.4<=x<3. else 1.


@contextmanager
def experiment():
    sub={k:v for k,v in g.rooms().items() if k in ('P81','P84')}
    with patch.dict(g.SURF,{'SDW':(-2.25,True)},clear=True),patch.object(g,'rooms',lambda:sub),patch.object(g,'mu',mu):
        yield


def freeze(dest):
    parent=dest.parent
    design=g.load(parent/'冻结.json')
    source=[Path(__file__),Path(score.__file__),g.EVID/'pressure.md']
    with experiment():
        layouts=g.rooms()
        dest.mkdir()
        g.sim.write(dest/'留出布局.json',layouts)
        design.update(layout=g.sha(dest/'留出布局.json'),grid=g.matrix(layouts),surfaces=g.SURF,
                      strip=[1.4,3.,.24],primary=g.sha(parent/'冻结.json'))
        design['sources'].update({str(p.relative_to(g.ROOT)):g.sha(p) for p in source})
        g.sim.write(dest/'冻结.json',design)


if __name__=='__main__':
    g.d.offline()
    step=sys.argv[1]
    path=Path(sys.argv[2])
    if step=='freeze':freeze(path)
    else:
        with experiment():
            {'run':g.run,'score':score.run}[step](path)
