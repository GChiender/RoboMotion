from s2r_hipphase.source import read
from pathlib import Path
from collections import Counter
import sys,numpy as np
p=Path(sys.argv[1])
def rd(k):return read(p/(k+'.csv'))
clips=[r['clip'] for r in rd('输入') if r['kind']=='lateral']
edge=[r for r in rd('边沿') if r['kind']=='lateral']
for age in [50,100,200]:
 for lag in ['0','5.5']:
  rows=[r for r in edge if r['age_ms']==str(age) and r['wheel_delay_ms']==lag]
  print(age,lag,len(rows),Counter(x['actual_status'] for x in rows),Counter(x['verdict'] for x in rows),Counter(x['hold_status'] for x in rows if x['actual_status']=='estimated'))
  if age==100:
   for r in rows:
    if r['actual_status']=='estimated':print(' ',*(r[k] for k in 'clip axis actual_high_ms sim_high_ms min_ms max_ms verdict hold_status'.split()))
for clip in clips:
 print(clip)
 for m in ('MIT','feedback'):
  rows=[r for r in rd('失配') if r['clip']==clip and r['signal']==m]
  for k in ['main_ms','half_ms','double_ms','proportional_ms']:
   events=sorted((float(r[k]),r['axis'][:-6]) for r in rows if r[k])
   print(m,k,events[:4])
  print([(r['axis'][:-6],round(float(r['main_ms']),1) if r['main_ms'] else None) for r in rows])
 for channel in ['qdiag','ufront','thigh','calf','wheel','speed']:
  test=[r for r in rd('周期') if r['clip']==clip and r['channel']==channel]
  y=test[4];g=[int(t['growth_ms']) for t in test if t['growth_ms']]
  print(channel,y['state'],y['first_ms'],y['last_ms'],len(g),min(g,default=''),max(g,default=''))
 for mode in ('speed_minus_wheel','wheel_minus_hip'):
  rows=[r for r in rd('同周期') if r['clip']==clip and r['comparison']==mode and r['factor']=='1.0' and r['width_ms']=='55']
  print(mode, 'real',[r['real_ms'] for r in rows],'sim',[r['sim_ms'] for r in rows])
