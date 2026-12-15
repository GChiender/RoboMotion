"""Local CPU timing, route receipts are synthetic events independent of planner time."""
import time,statistics,json,tempfile
from pathlib import Path
from patrol30.dispatch import Dispatch

def run(db):
    d=Dispatch('bench',db,[2,1,2,2])
    costs=[]
    passed=[]
    for i in range(1000):
        done=i%100==99
        stopped=(i==0 or i%100 in (0,1,99))
        start=time.perf_counter()
        r=d.tick(i*200,stopped,done=done,error_m=.05,error_deg=1.)
        costs.append((time.perf_counter()-start)*1000)
        if done:
            assert r['status'] in ('STEP_DONE','COMPLETED')
            passed.append(r['action_id'])
    assert len(set(passed))==10 and r['complete']
    d.close()
    return dict(frames=len(costs),mean_ms=statistics.mean(costs),p95_ms=sorted(costs)[949],total_s=sum(costs)/1000)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        print(json.dumps({'memory':run(':memory:'),'file':run(str(Path(t)/'bench.db'))},indent=2))
