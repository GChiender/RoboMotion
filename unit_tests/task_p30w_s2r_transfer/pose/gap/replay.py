"""Run original independent command verifier for the 36 new records."""
from pathlib import Path
import sys
from s2r_rgb.inputs import write
from s2r_rgb.unseen import unseen
from s2r_transfer.pose_gap import SCHEDULES, MODES

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify_pose import check

if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    rows={}
    for schedule in SCHEDULES:
        for mode in MODES:
            items={s['id']:check(root/schedule/mode,s['id'],s) for s in unseen()}
            print(schedule,mode,{k:sum(v[k] for v in items.values()) for k in ('total','navigated','changed')})
            rows[schedule+'/'+mode]=items
    write(dest,rows)
