from pathlib import Path
from s2r_headstart.transport_bench import read
from collections import Counter
import numpy as np
root=Path(__file__).parent
p=read(root/'正式/D逐对.csv')
s=read(root/'正式/D侧别.csv')
h=read(root/'正式/高频对照.csv')
def stats(x):
 print(len(x),sum(np.array(x)>0),sum(np.array(x)<0),np.round(np.percentile(x,[0,5,50,95,100])/1e6,6))
def show(rows,keys):
 for k in keys.split():
  print(k,end=' ')
  stats([int(r[k]) for r in rows if r[k]])
show(p,'clean_window prep_to_pair')
show(h,'bound_lead bound_idle bound_pad bound_gap')
print('times warm',sum(x['bound_rear']!=x['bound_join'] for x in h))
print('early per side',Counter((r['first'],r['decoded_before'])for r in p))
print('strict faults',[(i,r['faults'],r['safe_evidence'],r['strict']) for i,r in enumerate(p) if i in (2774,2775,2776)])
print('long >4ms queue',sum(int(x['wait'])>4e6 for x in s),sum(int(x['device_wait'])>4e6 for x in p))
print('excessive',[(x['seq'],x['camera'],x['stamp_gap']) for x in s if x['stamp_gap'] and int(x['stamp_gap'])>150000000])
print('min all imu ahead',min(int(p[int(x['seq'])]['t_first'])-int(x['imu_right_ns']) for x in s if x['imu_right_ns']))
for seq in [2775,2776,6935,8069,8070]:
 y=h[seq-7];print(seq,*(y[k] for k in ('bound_lead','bound_idle','idle','lead','shift','prev_feature_wait','slack','optimistic_slack')))
print('min clocks',len([r for r in h if r['bound_rear']!=r['bound_join']]),sum(int(r['bound_idle'])==0 for r in h))
