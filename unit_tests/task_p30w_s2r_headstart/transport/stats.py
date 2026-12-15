from pathlib import Path
from s2r_headstart.transport_bench import read
import numpy as np
from collections import Counter
root=Path(__file__).parent/'正式'
p=read(root/'D逐对.csv')
s=read(root/'D侧别.csv')
h=read(root/'高频对照.csv')
def col(rows,k):return np.array([int(x[k]) for x in rows if x[k]])
def stats(rows,k):
 vals=col(rows,k)
 print(k,'n',len(vals),'pos',sum(vals>0),'negative',sum(vals<0),'q ms',np.round(np.percentile(vals,[0,5,50,95,100])/1e6,4))
for k in ('lead','first_lead','window','diagnostic_window','selected_at_first','bracket_at_first','imu_before','strict','faults','safe_evidence','prev_overlap','paired_handoff','device_wait','same_release_shift','peer_wait','done_after_pair','prior_clear','last_rx_gap','first_after_pair'):stats(p,k)
print('start/end',sum(col(p,'started_before')),sum(col(p,'decoded_before')))
print('hint before',sum(int(x['first_result'])<=int(x['t_last']) for x in p))
print('coverage',Counter(x['first'] for x in p),Counter(x['sql'] for x in s))
for k in ('wait','decode','imu_age','imu_support','imu_support_at_own','imu_usable','udp_bracket','main_minus_udp','stamp_gap','rx_gap'):stats(s,k)
for k in ('lead','idle','prior_gap','late_gap','prev_feature_wait','queue','device','tail','optimistic_slack'):stats(h,k)
print('late',[(x['seq'],x['lead'],x['idle'],x['prev_feature_wait'],x['slack'],x['optimistic_slack']) for x in h if int(x['phases']) or x['source']=='2775'])
print('anomalous',[(x['seq'],x['first'],x['invalid'],x['strict']) for x in p if x['safe_evidence']=='0'])
print('2775',p[2775])
