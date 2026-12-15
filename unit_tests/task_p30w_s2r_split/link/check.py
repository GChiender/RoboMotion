"""Read back formal columns independently from the offline analysis package."""
import csv
from pathlib import Path
import numpy as np

here=Path(__file__).parent/'正式'
def rows(k):
    with (here/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

p=rows('D双摄')
frames=rows('D逐帧')
b=rows('B逐帧')
assert len(b)==3604 and sum(not x['s'] for x in b)==276
assert len(p)==5301 and len(frames)==10602
for i,r in enumerate(p):
    f,t=frames[i],frames[5301+i]
    assert f['seq']==t['seq']==r['seq']==str(i)
    assert f['camera']=='video2' and t['camera']=='video0'
    start=min(int(f['s']),int(t['s']))
    both=max(int(f['h']),int(t['h']))
    stem=min(int(f['v']),int(t['v']))
    assert both-start==int(r['legacy_pair_tx'])+max(int(f['q']),int(t['q']))-stem
    for side,v in [('front',f),('rear',t)]:
        get=lambda k:int(r[side+'_'+k])
        assert get('tx')==int(v['h'])-start+stem-int(v['q'])>0
        assert get('rx')==int(v['h']) and get('v')==int(v['v']) and get('dq')==int(v['q'])
        if r[side+'_lb']:
            assert get('udp_h')<=get('rx')
            assert get('lb')==(get('rx')-get('udp_h'))*100//101+get('udp_q')-get('dq')
    assert int(r['rx_diff'])==int(t['h'])-int(f['h'])
    assert int(r['diff_lb'])<=int(r['rear_tx'])-int(r['front_tx'])<=int(r['diff_hi'])
    if i:
        prev=int(p[i-1]['front_v'])-int(p[i-1]['margin'])
        assert int(r['old_age'])==both-start+stem-prev
        if r['udp_age_lb']:
            assert int(r['udp_age_lb'])==max(int(r[k+'_lb'])+int(r[k+'_dq']) for k in ('front','rear'))-prev
z=[r for r in p if r['udp_age_lb']]
assert len(z)==3800
assert [x['seq'] for x in z if int(x['udp_age_lb'])>250000000]==['2775']
assert sum(int(x['old_age'])<int(x['udp_age_lb']) for x in z)==1103
assert sum(int(x['front_tx'])<int(x['front_lb']) for x in z)==1301
assert sum(int(x['rear_tx'])<int(x['rear_lb']) for x in z)==1103
assert sum(int(x['rx_diff'])<0 for x in p[7:])==38
r=p[2775]
assert [int(r[k]) for k in ('rx_diff','dq_diff','same_lb','udp_age_lb','old_age')]==[53645574,9200042,253426338,266786996,266832593]
assert int(r['rear_rx'])-int(r['front_decode_done'])==49172635
assert int(r['first_result'])-int(r['rear_rx'])==51453197
assert int(r['finish'])-int(r['rear_rx'])==90728769
links=rows('2775载荷对照')
assert len(links)==len(set(x['sha256'] for x in links))==67
gaps=rows('双路间收包')
assert len(gaps)==5301
q=sorted(int(x['main_quiet']) for x in gaps[7:] if x['main_quiet'])
assert len(q)==5292 and q[-2:]==[14235119,44764079]
a=gaps[2775]
delays=[int(x['main'])-int(x['udp']) for x in links if int(a['main_start'])<int(x['udp'])<int(a['main_end'])]
assert len(delays)==56 and sum(t>20000000 for t in delays)==41 and np.median(delays)==26575931
y=rows('拆分15Hz')
assert len(y)==8074 and sum(x['change']=='0' for x in y)==7978
assert sum(int(x['change'])<0 for x in y)==72 and sum(int(x['lead'])<0 for x in y)==39
for i,x in enumerate(y):
    r=p[7+i%5294]
    assert int(x['rf'])==int(x['qf'])+int(r['front_tx'])
    assert int(x['rr'])==int(x['qr'])+int(r['rear_tx'])
    assert max(int(x['rf']),int(x['rr']))==int(x['join'])==int(x['old'])+int(x['change'])
    if i:assert all(int(x[k])>int(y[i-1][k]) for k in ['rf','rr','old','join'])
assert [(r['k'],r['image_seq'],r['lead'],r['change']) for r in y if r['d_seq']=='2775']==[
    ('2768','1940','53671199','0'),('8062','1933','53644824','0')]
print('D 10602 sides, B 3604, 3800 UDP witnesses per side, 67 matched packets, 8074 projected pairs verified')
