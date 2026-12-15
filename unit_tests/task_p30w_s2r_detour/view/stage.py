from pathlib import Path
import shutil,sys
from s2r_detour import view
root=Path(sys.argv[1])
for src,out,prefix in [('s2r_watch','候位调度01/match',''),('s2r_detour','实验/复验','avoid_')]:
    branch=Path('unit_tests/task_p30w_'+src+'/main')/('match' if not prefix else '复验')
    files=['设计.json']+[prefix+k+'/lookout/'+site+'-body.npz'for k in view.KINDS for site in view.SITES]
    for rel in files:
        fn=root/out/rel
        fn.parent.mkdir(parents=True,exist_ok=True)
        with fn.open('xb')as f:f.write((branch/rel).read_bytes())
