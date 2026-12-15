from s2r_coasting.trial import *
from collections import Counter
import numpy as np
u=read(HERE/'汇总/总表.csv')
for name in ['分组','调度']:
 rows=read(HERE/('汇总/'+name+'.csv'))
 if name=='调度':
    print(Counter(r['decision'] for r in rows));continue
 for r in rows:print(*(r[k] for k in 'stage strategy phase runs passed completed changed_stops blocked review'.split()),*(round(float(r[k]),3) for k in 'max_post_turn_deg min_margin max_overlap_ms worst_mm worst_deg mean_end_s'.split()))
g=[r for r in u if r['stage']=='holdout' and r['strategy']=='long']
for r in g:
 if r['phase']=='unmarked' or r['chosen']=='0':
    print(*(r[k] for k in 'site kind chosen reason entry_ms deny_ms zero_ms stable_ms overlap_ms visible_frames observed_count'.split()))
for phase in ['lane','unmarked']:
 y=[r for r in g if r['phase']==phase];print(phase,Counter((r['visible_frames'],r['observed_count'],r['vision_ms'],r['entry_ms']) for r in y))
for phase in ['dev','test','holdout']:
 print(phase,Counter((x['strategy'],x['delta']) for x in read(HERE/'汇总/配对.csv') if x['stage']==phase))
print('TOTALS',len(u),sum(int(r['completed']) for r in u),sum(int(r['signed']) for r in u),sum(int(r['chosen']) for r in u))
