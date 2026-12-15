"""Same six roads. Shift only the fault onset. Keep the full original route."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_crossdepth.common import Freeze

from . import fault_run

class Early(Freeze):
    def active(self,name,t):
        return super().active(name,t+2000)
    def range_read(self,t,value):
        return super().range_read(t+2000,value)

def run(root,site,arm):
    if arm=='healthy':raise ValueError('separate healthy control')
    with patch.object(fault_run,'Freeze',Early):
        fault_run.run(root/'early',site,arm)

if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
