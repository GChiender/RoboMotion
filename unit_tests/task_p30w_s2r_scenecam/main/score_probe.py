from s2r_scenecam.run import *
from s2r_jointpatrol import audit
from concurrent.futures import ProcessPoolExecutor
def do(g):
    r=HERE/'先导'/g
    spec=load(r/'设计.json')
    s=load(r/'回执.json')[0]
    row,stations=audit.score((r,spec,s))
    print(g,{k:row[k] for k in ('reason','restarts','graph_span_ms','passed','strict500','body_fixed_ms','docked')},len(stations))
with ProcessPoolExecutor(3) as pool:list(pool.map(do,GROUPS))
