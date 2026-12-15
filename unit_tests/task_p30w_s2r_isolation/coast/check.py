"""Cross-check archived tables without using the motion analysis implementation."""
import csv
from collections import Counter
import json
from pathlib import Path

root=Path(__file__).parent/'正式'
def rows(k):
    with (root/(k+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

cat=json.loads((root/'目录.json').read_bytes())
assert len(cat['sessions'])==7 and sum(x['n'] for x in cat['sessions'])==529205
assert sum(x['files'] for x in cat['sessions'])==837
assert len(cat['pulses'])==24 and len(rows('自动'))==8
assert {x['status'] for x in rows('自动')}=={'aborted'}
d={z['key']:z for z in rows('动作')}
assert Counter(x['grade'] for x in d.values())=={'短脉冲':8,'全段':13,'仅尾段':1,'未激励四轮':2}
assert len(rows('16轴'))==224 and len(rows('分窗'))==83
assert len(rows('时钟'))==73 and len(rows('副本'))==48
for t,n in [('imu',26057),('state',65138),('target',65150)]:
    m=[x for x in rows('副本') if x['signal']==t]
    assert all(x['main']==x['mirror']==x['matched'] and not int(x['unequal']) for x in m)
    assert sum(int(x['main']) for x in m)==n
for k,z in d.items():
    if not z['hold']:continue
    hold=int(z['hold'])
    assert abs((hold-int(z['off']))/1e6-float(z['delay_ms']))<1e-10
    assert float(z['delay_prev_ms'])<float(z['delay_ms']) and float(z['spread_ms'])==0
    a=[x for x in rows('16轴') if x['key']==k]
    assert {x['axis'] for x in a}=={g+'_'+part+'_joint' for g in ('FL','FR','RL','RR') for part in ('hip','thigh','calf','foot')}
    for x in a:
        assert float(x['command_age_max_ms'])<4
        if '_foot_' in x['axis']:
            assert x['release_ns']==z['hold'] and x['tracking_field']=='dq'
            assert float(x['command_dq_hold'])==float(x['kp_hold'])==0 and float(x['kd_hold'])==5
        else:assert x['tracking_field']=='q'
    window={x['phase']:x for x in rows('分窗') if x['key']==k}
    assert window['lead']['last']==window['mit_400']['begin']
    for p,x in window.items():
        assert float(x['gyro'])*int(z['sign'])==float(z[p]) and int(x['last'])<int(z['limit'])
    assert abs(float(z['mit_400'])-float(z['projected_yaw']))<.009
    assert float(z['min_adjacent'])*float(z['max_adjacent'])>0
    assert abs(float(window['mit_400']['span_ms'])-400)<.01
    scores={x['stage']:x for x in rows('时钟') if x['key']==k}
    assert int(scores['tail']['valid'])
    assert int(scores['pulse+tail']['valid'])==int(k!='C16')
    assert int(scores['pulse+tail']['jumps'])==int(scores['pulse+tail']['errors'])==0
for k in ('C14','C15','C17','C18'):
    r=d[k]
    assert 28.85<float(r['delay_ms'])<29.71 and r['peak']==r['minimum']=='0.18'
    assert float(r['mit_400'])<-1 and float(r['mit_200'])<0<float(r['mit_100'])
    assert 60<float(r['reverse_ms'])<127
assert [int(d[k]['feedforward_packets']) for k in ('D7','D8','D9','D10')]==[190,0,710,0]
assert min(float(d[k]['mit_400']) for k in ('D7','D9'))>max(float(d[k]['mit_400']) for k in ('D8','D10'))
assert 0<float(d['C9']['mit_400'])<float(d['C10']['mit_400'])
print('7 sessions, 837 complete shards, 529205 SE2, 24 yaw pulses, 14 holds, 224 axes, 83 windows verified')
