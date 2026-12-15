"""Offset sensitivity, fresh MuJoCo simulation for each historical input window."""
import json,sys
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from . import condition as c
from .mission import write,sha,require,unseen,layouts


def centers(frames):
    keys=defaultdict(list)
    for r in frames:
        if r['camera']=='video0' and r['refs']['imu'].get('chunk'):
            keys[r['refs']['imu']['chunk']].append(r['seq'])
    return {k:sorted(s)[len(s)//2] for k,s in keys.items()}


def worker(job):
    dest,source,k,i=job
    stream,errors=c.source(source,'D')
    head=stream[i]
    require(head['seq']==i,'sequence')
    t=head['ready_ns']
    folder=dest/f'C{k:02d}'
    folder.mkdir()
    scene=next(s for s in unseen()+layouts() if s['id']=='P39')
    with patch.object(c,'source',return_value=(stream[i:],[(u,e) for u,e in errors if u>=t])):
        r=c.dynamic((folder,scene,'sr9','D',source))
    r.update(chunk=k,seq=i,age_ns=head['age_ns'],start_ns=t,alarm=head['alarm'])
    write(folder/'results.json',[r])
    return r


def run(out,source):
    with (source/'frames.jsonl').open() as f:indices=centers(map(json.loads,f))
    require(set(indices)==set(range(1,28)),'missing')
    out.mkdir()
    write(out/'design.json',dict(centers=indices,source=sha(source/'full.jsonl'),script=sha(Path(__file__))))
    with ProcessPoolExecutor(max_workers=5) as pool:
        records=list(pool.map(worker,[(out,source,k,s) for k,s in sorted(indices.items())]))
    write(out/'results.json',records)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
