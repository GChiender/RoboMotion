"""Post-hoc P71, both models and the observed capstone. Do not replace the original."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys,math
import numpy as np
from s2r_async import route,assess
from s2r_dispatch.collate import csv_out
from physics import verify


def job(args):
    camera,maps,out,model=args
    earlier=route.spin.good
    def guarded(data):
        return earlier(data) and all(math.hypot(*v)<=.049 for v in data)
    with patch.object(route.spin,'good',guarded):
        record=route.run((out/'goal',camera,maps,'P71',model,'goal','normal'))
    scene=route.load(maps)['P71']
    a,b,c,d=assess.check((out,camera,scene,record,'margin'))
    rows=verify((out/'goal'/record['folder'],dict(scene,id='P71',name=scene['label'])))
    return record,a,b,rows


def run(cam,maps,out):
    route.mission.offline()
    out.mkdir()
    (out/'goal').mkdir()
    with ProcessPoolExecutor(2) as pool:
        records,summary,acks,rows=zip(*pool.map(job,[(cam,maps,out,m) for m in route.mission.DYNAMICS]))
    route.write(out/'results.json',records)
    csv_out(out/'任务.csv',summary)
    csv_out(out/'变化.csv',[r for g in acks for r in g])
    csv_out(out/'复验.csv',[r for g in rows for r in g])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
