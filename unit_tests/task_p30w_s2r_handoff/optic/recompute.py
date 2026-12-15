"""In-memory regeneration of output tables. Never modifies a sealed file."""
import csv,io,json,sys,time
from pathlib import Path
import numpy as np
import release
import s2r_handoff.optic_atlas as atlas
import s2r_handoff.optic_score as score
s,out=map(Path,sys.argv[1:])
def check(p,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader();w.writerows(rows)
    assert p.read_bytes()==f.getvalue().encode('utf-8-sig'),p
    print('byte exact',p.name,len(rows),flush=True)
def summary(p,obj):assert json.loads(p.read_text())==obj
durations=[]
def elapsed(*args,**kwargs):
    t=time.perf_counter()
    y=fn(*args,**kwargs)
    durations.append((time.perf_counter()-t)*1000.)
    return y
atlas.cv2.setNumThreads(1)
atlas.cv2.ocl.setUseOpenCL(False)
atlas.write=score.write=release.write=check
score.dump=summary
fn=atlas.locate
atlas.locate=elapsed
for group in ['D1','D2']:
    atlas.compute(s,out,group)
    score.compare(s,out,group)
    release.run(s,out,group)
print('coarse and fine lookup per side ms, count median p95 max',len(durations),*np.percentile(durations,[50,95,100]))
