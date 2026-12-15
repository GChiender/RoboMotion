"""Replay all main interventions and restore the patrol audit in scratch space."""
from . import infer,shared,memory,closed,second,transfer,sweep,red_report
from .source import HERE,require,Path
from s2r_rebound.recheck import same
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
CHECKS={'观测':infer,'共时':shared,'记忆':memory,'闭环':closed,'二拍':second,'跨段':transfer,'余量':sweep}
def check(k):
    with tempfile.TemporaryDirectory() as d:
        q=Path(d)/k
        CHECKS[k].run(q)
        same(q,HERE/k)
    return k
def main(n):
    require(1<=n<=16,'workers')
    with ProcessPoolExecutor(min(n,4)) as pool:items=list(pool.map(check,CHECKS))
    red_report.run(HERE.parent/'redundant',n,True)
    print('逐字节复算一致',','.join(items),'巡检复核通过')
if __name__=='__main__':main(int(sys.argv[1]))
