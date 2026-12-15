"""Deterministic reproduction, reading only the previously frozen route archives."""
import csv
import sys
from pathlib import Path
from . import pose_branch, pose_inventory, pose_probe


def main(dest):
    tasks, events = pose_inventory.collect()
    pairs, boundaries = pose_branch.run(events)
    search = pose_probe.collect(events)
    if len(tasks) != 96 or len(events) != 14 or len(search) != 90:
        raise ValueError('incomplete inventory')
    for a in search:
        if a['phase'] == 'threshold' and a['gain'] == .8 and a['threshold'] == .04:
            b, = [r for r in pairs if r['method']=='trim' and r['site']==a['site'] and r['group']=='单穿']
            if abs(a['goal_deg'] - b['goal_deg']) > 1.e-8:
                raise ValueError('probe mismatch')
    dest.mkdir(exist_ok=False)
    for title, rows in [('任务',tasks),('触发',events),('短段',pairs),('轨迹',boundaries),('选参',search)]:
        with (dest/(title+'.csv')).open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(title, len(rows), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
