from s2r_passage import audit as a
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
source=a.study.HERE/'实验'
dest=Path(sys.argv[1])
todo=a.jobs(source,True)
selected=[task for task in todo if task[3][0]=='R501']
assert len(selected)==16
dest.mkdir()
out=dest/'核验'
out.mkdir()
(dest/'实验').symlink_to(source,target_is_directory=True)
with ProcessPoolExecutor(4) as pool:
    values=list(pool.map(a.one,selected))
groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
    a.save(out,name,rows)
    print(name,len(rows))
