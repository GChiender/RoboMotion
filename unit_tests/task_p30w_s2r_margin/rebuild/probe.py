from s2r_margin import rebuild as r
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,numpy as np
backup,kit=map(Path,sys.argv[1:])
p=r.lib.helper(kit)
manifest=p.pinned(kit,Path('inputs.json'),r.KIT)
sim,primary=p.indexes(backup)
with np.load(p.check_file(backup,primary['全场母源.npz'])) as d:cases=r.extract(p,d)
with TemporaryDirectory(dir=kit.parent) as tmp:
 for tag in [None,'package','.urdf','cutoff_audit.py']:
  x=r.run(p,kit,manifest,Path(tmp)/str(tag),cases[0],tag)
  if tag is not None:print(x);continue
  row,path=x; print(row)
  ref=sim[r.PREFIX+'D1.npz']
  with np.load(path) as z,np.load(r.source(p,backup,sim,r.PREFIX+'D1.npz')) as w:
   for key in r.METHODS:
    for c in r.CHANNELS:
     v=w['e1_'+key+c];q=z[key+c][:len(v)]
     print(key,c,r.cut.exact(v,q),v.shape,abs(v-q).max())
