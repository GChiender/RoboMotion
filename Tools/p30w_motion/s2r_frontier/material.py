"""Prespecified 2 s sensitivity study. No change to the reference controller."""
import sys
from unittest.mock import patch
from pathlib import Path
from . import surface as s

GRID=(4,5,6,8,12,16,24)
CASES={f'mu{i:02}':(i/100.,100,False) for i in GRID}
ARMS=('base','straight')
DESIGN=s.PLAN.with_name('material.md')

def main(o,dest,workers):
    with patch.object(s,'CONDITIONS',CASES),patch.object(s,'METHODS',ARMS),patch.object(s,'PLAN',DESIGN):
        s.run(o,dest,workers)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
