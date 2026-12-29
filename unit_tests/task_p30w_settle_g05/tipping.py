"""Timing of asymmetric supports relative to a high-speed pulse, no plant feedback."""
from no_reset_trace import group,ROOT,tl
from concurrent.futures import ProcessPoolExecutor
from raw_review import PreserveRaw
import sys
CASES=[(150,2),(150,22),(150,30),(151,30),(155,7),(155,12),(155,21),(155,34),
 (157,9),(160,6),(160,16),(162,5),(162,13),(162,32),(163,45),(164,45),
 (169,5),(170,4),(171,13),(173,41)]
if __name__=='__main__':
    path=ROOT/sys.argv[1];path.mkdir()
    with ProcessPoolExecutor(5)as p:
        rr=list(p.map(group,[(path,PreserveRaw,n,g)for n,g in CASES]))
    tl.table(path/'time.csv',rr)
    for r in rr:print(r['n'],r['g'],r['saturated'],r['tilted'],r['last'],round(r['tilt'],2))
