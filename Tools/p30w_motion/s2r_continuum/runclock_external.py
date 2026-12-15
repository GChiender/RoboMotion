"""Bind the identical dual capture/dequeue clock, accepting only changed ordered completion times."""
from pathlib import Path
import csv
from .runclock import partition,MS
from .runclock_scene import measured,sha,require,base

FIELDS=('seq','front_ns','rear_ns','dq_ns','commit_ns','margin_ns')
def parse(path):
    originals=measured()
    if not path:return originals
    digest=sha(path)
    with path.open(encoding='utf-8-sig') as f:
        src=csv.DictReader(f)
        require(all(src.fieldnames.count(k)==1 for k in FIELDS),'clock columns')
        rows=[tuple(int(item[k]) for k in FIELDS) for item in src]
    require(sha(path)==digest and len(rows)==len(originals),'clock length')
    for a,b in zip(rows,originals,strict=True):
        require(a[:4]==b[:4] and a[-1]==b[-1] and a[4]>a[3],'wrong camera')
    partition(rows,0)
    return rows
def whole(rows):
    return {((r[2]+20*MS-1)//(20*MS))*20:r for r in rows}
