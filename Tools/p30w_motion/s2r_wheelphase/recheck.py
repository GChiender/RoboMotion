"""Rebuild physical traces and telemetry summaries in an empty scratch directory."""
from .source import *
from . import roll,longer,cross,tables,audit
from s2r_rebound.recheck import same
from tempfile import TemporaryDirectory
import sys
def check(n):
    require(1<=n<=20,'workers')
    with TemporaryDirectory(dir=HERE) as d:
        temp=Path(d)
        for p,fn in [('物理',roll.run),('延伸',longer.evaluate),('轮时差',cross.run)]:
            fn(temp/p,n);same(HERE/p,temp/p)
        tables.run(temp/'对照',temp);same(HERE/'对照',temp/'对照')
        audit.run(HERE/'停车',temp/'复核',n);same(HERE/'复核',temp/'复核')
        print('物理、延伸、轮时差、对照、复核全部重算一致')
if __name__=='__main__':check(int(sys.argv[1]))
