import sys,csv,json,hashlib
from pathlib import Path
from collections import Counter
from s2r_corridor.yaw import ROOT,sha
import numpy as np
out=Path(sys.argv[1])
def data(name):
    with (out/f'{name}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
s=data('切换');m=data('任务')
assert len(s)==376 and len(m)==31
assert all(int(x['strict_pair']) and not int(x['early']) for x in m)
assert all(float(x['accepted_next'])==0 and float(x['peak_late_rad_s'])<=.05 for x in s)
assert sum(int(x['bad_frames']) for x in s)==118
assert len(list(out.rglob('trace.npz')))==18
for name,count in [('到位',438),('恢复',31),('点检',93),('余量',438),('对照',16),('腿轴',264)]:
    rows=data(name)
    assert len(rows)==count
    if name in ('到位','恢复'):assert all(int(r['strict']) for r in rows)
for mode,a,b in [('cap',53,30),('local',20,8),('bounded_cap',16,7)]:
    d=[v for v in data('同窗') if v['arm']==mode]
    assert sum(int(v['prior_bad']) for v in d)==a and sum(int(v['new_bad']) for v in d)==b
for x in data('分解'):
    assert abs(sum(float(x[k]) for k in ('hub','rotation','legs','rim'))-float(x['max_sample_mm_s']))<1.e-8
print('verified 31 runs, 16 pairs, 376 waits, 438 receipts, 31 resumptions, 264 joint checks')
if '--inventory' in sys.argv:
    sources=[f for pattern in ('Tools/p30w_motion/s2r_corridor/yaw*.py','unit_tests/task_p30w_s2r_corridor/yaw/*.py') for f in ROOT.glob(pattern)]
    with (out/'复核.json').open('x') as f:
        json.dump({'source':{str(p.relative_to(ROOT)):sha(p) for p in sources},'tests':{'unit':8,'prior':21},
                   'trace_count':18,'sealed_references':13,'numpy':np.__version__},f,ensure_ascii=False,indent=2)
