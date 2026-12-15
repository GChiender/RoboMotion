"""Check against the existing independent per-command reconstruction."""
from pathlib import Path
import sys
from s2r_rgb.inputs import write
from s2r_rgb.unseen import unseen
from s2r_transfer.pose_drift import MODES

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify_pose import check

if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    rows={}
    for mode in MODES:
        items={s['id']:check(root/mode,s['id'],s) for s in unseen()}
        print(mode,{k:sum(v[k] for v in items.values()) for k in ('total','navigated','changed')})
        rows[mode]=items
    write(dest,rows)
