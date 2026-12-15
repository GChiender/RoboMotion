"""Stage only the four designs and matching 84 pose files, never edit the original."""
from pathlib import Path
import sys
from s2r_vantage.view import MODES,KINDS,SITES

out=Path(sys.argv[1])
old=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01/复验')
for mode in MODES:
    path=old if mode=='old' else Path(__file__).resolve().parents[1]/'main/路线'/mode
    dest=out/('盲口绕行01/复验' if mode=='old' else '实验/路线/'+mode)
    for rel in ['设计.json']+['avoid_'+k+'/lookout/'+s+'-body.npz' for s in SITES for k in KINDS]:
        p=dest/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb')as fp:fp.write((path/rel).read_bytes())
