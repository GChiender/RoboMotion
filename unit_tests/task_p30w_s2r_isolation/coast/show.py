from pathlib import Path
import csv,json
d=Path(__file__).parent/'正式'
def data(name):
    with (d/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
cat=json.loads((d/'目录.json').read_bytes())
print('Total',sum(i['files'] for i in cat['sessions']),sum(i['n'] for i in cat['sessions']))
cols='key trial grade peak seconds active_gyro delay_ms spread_ms lead se2_400 mit_100 mit_200 mit_400 projected_yaw mit_1000 rate wheel residual hold_feedforward'.split()
print(' '.join(cols))
def fmt(s):
    try:return f'{float(s):.4f}'
    except:return s
for row in data('动作'):
    if row['grade']!='短脉冲':print(' '.join(fmt(row.get(k,'')) for k in cols))
for row in data('副本'):
    if not row['main']==row['mirror']==row['matched']:print(row)
for row in data('时钟'):
    if row['stage'] in ('pulse+tail','pulse+600') and row['valid']=='0':print(row)
print('counts')
for k in ('时钟','副本','动作','分窗','16轴'):print(k,len(data(k)))
