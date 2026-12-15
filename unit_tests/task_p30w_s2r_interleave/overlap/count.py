from pathlib import Path
from s2r_interleave.overlap_score import *
d=Path(__file__).parent
for src in (d/'run').glob('*.csv'):
 arm=src.stem
 dues=load(d/'时钟.json')[arm.lstrip('abcdefghijklmnopqrstuvwxyz')]
 records=read(src)
 truth=read(OLD/'正式/逐对.csv')[:584]
 stats,changed=score(arm,records,dues,truth)
 print(arm,len(changed),[(k,stats[k]) for k in ('pairs_s','started_early','overlap_ms','overtakes','under50','total_under50','first95','wait95','service95','due_latency95')])
