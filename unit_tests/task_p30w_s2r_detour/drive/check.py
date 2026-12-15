from pathlib import Path
import csv,sys,json,hashlib
from statistics import mean
p=Path(__file__).resolve().parent/'正式'
receipt=json.loads((p/'回执.json').read_text())
for k,h in receipt['files'].items():
    assert hashlib.sha256((p/k).read_bytes()).hexdigest()==h
def load(f):
    with (p/f).open(encoding='utf-8-sig')as fd:return list(csv.DictReader(fd))
a=load('轴向平衡.csv');b=load('组间.csv');c=load('报告误差.csv');d=load('转向对照.csv')
assert len(a)==768 and len(d)==64 and len(b)==16 and len(c)==160 and len(load('转向逐轴.csv'))==1216
print('closure',max(float(r['sim_closure_peak'])for r in a))
for row in b:
    print(row['group'],row['part'],row['given'],*[round(float(row[k]),6) for k in ('RL50','RL','RR','wheel','gyro','leg','RL_ok','wheel_ok')])
for r in a:
    if r['wheel_axis']=='RL' and r['start_ms']=='50' and r['part']=='base' and r['given']=='1':
        print(r['case'],*[round(float(r[k]),5) for k in ('real_v_min','real_v_max','real_effort2','real_PD','sim_contact','passive_lo','passive_hi','passive_gap','sensitivity_gap','sim_N')])
for t in (-1000,0,50,80):
    rows=[r for r in c if int(r['start_ms'])==t and r['group']=='review' and (t!=0 or int(r['end_ms'])==200)]
    for axis in ('all','RL'):
        rr=[r for r in rows if axis=='all' or r['axis']==axis]
        print(t,axis,*[round(mean(float(r[k])for r in rr),6)for k in ('direct','rmse','persistence','feedback_rms')])
for r in d:
    if r['group']=='review'and r['given']=='1':
        print(r['case'],r['part'],*[round(float(r[k]),6)for k in ('RL50','RL','gyro')])
