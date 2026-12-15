from pathlib import Path
import csv,numpy as np
d=Path(__file__).parent/'正式'
def rows(name):
    with (d/(name+'.csv')).open() as f:return list(csv.DictReader(f))
allrows=rows('跨镜头')
scores=rows('评分')
for ch in ['xy','z','xyz']:
 for lens in ['clock','nominal','row']:
  for shift in [0,5,-5,10,-10]:
   vs=[]
   for variant in ['base','third','mirror']:
    selected=[r for r in allrows if r['channel']==ch and r['variant']==variant and int(r['delta_ms'])==shift and r['lens']==lens]
    a=np.array([float(r['test_pairs']) for r in selected])
    v=np.array([float(r['centered_rmse']) for r in selected]);vs.append(v)
   print(ch,lens,shift,[round((a@v**2/a.sum())**.5,5) for v in vs],(vs[1]<vs[0]).sum(),(vs[1]<vs[2]).sum())
   if lens=='clock' and shift==0:
    for i,r in enumerate(selected):print(r['event'],r['train_cam'],*[round(v[i],5) for v in vs])
for ch in ['xy','z']:
 for lens in ['clock','nominal','row']:
  vs=[]
  for name in ['gyro','imu','no_stride','no_high','full','period']:
   selected=[r for r in scores if r['channel']==ch and r['reference']==name and int(r['shift_ms'])==0 and r['lens']==lens]
   a=np.array([float(r['n']) for r in selected])
   v=np.array([float(r['centered_rmse']) for r in selected]);vs.append(v)
  print(ch,lens,[round((a@v**2/a.sum())**.5,5) for v in vs],(vs[0]<vs[3]).sum(),(vs[0]<vs[4]).sum(),(vs[5]<vs[4]).sum())
  if lens=='clock':
   for i,r in enumerate(selected): print(r['event'],r['camera'],*[round(v[i],5) for v in vs])
