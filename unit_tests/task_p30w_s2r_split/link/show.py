from pathlib import Path
import numpy as np
import csv
root=Path(__file__).parent/'正式'
def rows(k):
 with (root/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def stats(name,values):
 x=np.array(values)
 print(name,len(x),np.round(np.percentile(x,[0,5,50,95,99,100])/1e6,5),'negative',sum(x<0))
p=rows('D双摄')[7:]
for s in ('front','rear'):
 for k in ('tx','lb','probe'):
  field=s+'_'+k
  stats(field,[int(x[field]) for x in p if x[field]])
 for k in ('probe','lb'):
  a=s+'_tx';b=s+'_'+k
  stats(a+' minus '+b,[int(x[a])-int(x[b]) for x in p if x[b]])
for k in ('rx_diff','legacy_pair_tx','old_age','same_lb','udp_age_lb'):
 vals=[int(x[k]) for x in p if x[k]]
 stats(k,vals)
 print(k,'>250',sum(x>250000000 for x in vals))
for k in ('old_gap','split_gap','front_gap','rear_gap','lead','change'):
 vals=[int(x[k]) for x in rows('拆分15Hz') if x[k]]
 stats(k,vals)
 print('same',sum(x==0 for x in vals))
b=rows('B逐帧')
for epoch in ('1','2','28'):
 arr=[x for x in b if x['epoch']==epoch and int(x['seq'])>=7]
 stats('B'+epoch,[int(x['tx']) for x in arr if x['tx']])
 print('missing',sum(not x['tx'] for x in arr))
