from pathlib import Path
import sys,numpy as np
from collections import Counter
from s2r_hipphase.source import read
p=Path(sys.argv[1])
def rd(k):return [r for r in read(p/(k+'.csv')) if r['kind']=='lateral']
def median(items,k):return np.median([float(r[k]) for r in items])
raw=rd('局部重播')
for age in ('120','200'):
 a,b=[[r for r in raw if r['age_ms']==age and r['wheel_delay_ms']==lag and r['inside']=='1'] for lag in ('0','5.5')]
 print(age,len(a),len(b),Counter((r['actual_events'],r['pred_events']) for r in a),Counter((r['actual_events'],r['pred_events']) for r in b))
 pairs=[(x,y) for x,y in zip(a,b) if x['error_ms'] and y['error_ms']]
 print(len(pairs),[np.median([float(r[j][k]) for r in pairs]) for j,k in [(0,'actual_ms'),(0,'pred_ms'),(1,'pred_ms')]])
 print('timing',[(np.mean([abs(float(r[j]['error_ms'])) for r in pairs]),Counter(int(r[j]['error_ms']) for r in pairs)) for j in [0,1]])
 for k in ['wheel','leg','hip','gyro']:
  print(k,np.mean([float(r[k]) for r in a]),np.mean([float(r[k]) for r in b]),sum(float(x[k])>float(y[k]) for x,y in zip(a,b)))
 for clip in dict.fromkeys(x['clip'] for x in a):
  print(clip, [(x['actual_ms'],x['pred_ms'],y['pred_ms']) for x,y in zip(a,b) if x['clip']==clip],[(round(float(np.mean([float(r['wheel']) for r in group if r['clip']==clip])),3)) for group in (a,b)])
print('prior')
for r in rd('切换前'):
 if r['begins_ms']:print(r['clip'],r['signal'],r['axis'],r['begins_ms'],round(float(r['before']),4),round(float(r['after']),4))
for ref in ('speed_minus_wheel','wheel_minus_hip'):
 rows=[x for x in rd('同周期') if x['comparison']==ref and x['paired']=='1' and x['factor']=='1.0' and x['width_ms']=='55']
 print(ref,len(rows),[median(rows,j) for j in ['real_ms','sim_ms','delta_ms']],sum(float(r['delta_ms'])<0 for r in rows))
 for k in ('35','55','75'):
  for l in ('0.75','1.0','1.25'):
   x=[x for x in rd('同周期') if x['comparison']==ref and x['paired']=='1' and x['factor']==l and x['width_ms']==k]
   print(k,l,len(x),[median(x,j) for j in ['real_ms','sim_ms','delta_ms']])
