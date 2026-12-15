"""Rebuild all local physics estimates and independently audit stored patrol traces."""
from .source import *
from . import experiment,shrink,score,audit,range_run
from s2r_rebound.recheck import same
from tempfile import TemporaryDirectory
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
def one(pair):
    label,e=pair
    seed,row=next((q,p) for q,p in pairs if q['site']==e['site'] and q['case']=='range')
    seed={k:e[k] for k in seed}
    with patch.object(audit,'trigger',range_run.ready):
        rec,_=audit.check_row((HERE/label,(seed,row)))
    require(all(str(v)==e[k] for k,v in rec.items() if v is not None),'braking')
def check(n):
    global pairs
    require(1<=n<=20,'workers')
    with TemporaryDirectory(dir=HERE) as d:
        temp=Path(d)
        experiment.run(temp/'物理',n);same(HERE/'物理',temp/'物理')
        score.run(temp/'对照',temp);same(HERE/'对照',temp/'对照')
        shrink.run(temp/'缩放',n);shrink.tables(temp/'缩放');same(HERE/'缩放',temp/'缩放')
        audit.run(HERE/'停车',temp/'复核',n);same(HERE/'复核',temp/'复核')
        pairs=range_run.pairs()
        with ProcessPoolExecutor(n,mp_context=experiment.multiprocessing.get_context('fork')) as pool:
            list(pool.map(one,[(label,e) for label in ['低障','测距'] for e in read(HERE/label/'制动.csv')]))
        print('物理、对照、缩放全部重算一致，复核 204 次停车一致')
if __name__=='__main__':check(int(sys.argv[1]))
