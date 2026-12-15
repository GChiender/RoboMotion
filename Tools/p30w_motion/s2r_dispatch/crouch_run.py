"""Append-only offline posture study."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
from . import crouch as c,crouch_trial as t


def one(job):
    row,scene,dest=job
    r=t.evaluate(row,scene,dest)
    print(row['file'],r['sit']['screen'],r['sit']['max_xy_mm'],r['rise'] is not None,flush=True)
    return row['file']


def run(dest):
    c.offline()
    cases=t.cases()
    sources=c.physical_files()+[c.PARK/'逐次.csv']
    need=c.need
    ref=c.audit_reference()
    need(len(ref)==5 and all(r['peak_rad']<=.0004 and abs(r['ms_delta'])<=4 for r in ref),'profile mismatch')
    dest.mkdir()
    (dest/'试次').mkdir()
    files=[c.MAP,c.PLAN,c.SOURCE/'故障.csv',Path(__file__),Path(c.__file__),Path(t.__file__)]
    info=dict(maps=c.SELECT,reference=ref,branch_ms=t.DETECT_TO_BRANCH,
              cases=[(row['file'],row['sha']) for row,_ in cases],
              code={str(p.relative_to(c.ROOT)):c.sha(p) for p in files},
              historical={str(p.relative_to(c.EXP)):c.sha(p) for p in sources})
    with (dest/'设计.json').open('x') as f:json.dump(info,f,ensure_ascii=False,indent=2)
    with ProcessPoolExecutor(6) as pool:ids=list(pool.map(one,[(r,s,dest) for r,s in cases]))
    need(len(set(ids))==48,'trials')


if __name__=='__main__':run(Path(sys.argv[1]))
