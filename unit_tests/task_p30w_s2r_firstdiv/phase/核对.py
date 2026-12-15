"""Second pass on source identities, phases, timing envelopes and frozen results."""
import sys,json,sqlite3,math
from pathlib import Path
import numpy as np
from s2r_firstdiv.time_grid import HERE,B,ROOT,OLD,PIN,clock_b,read,sha,timing
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
dest=HERE/'正式'
rep=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'重算'
assert __debug__ and sha(OLD/'SHA256SUMS')==PIN
cx=sqlite3.connect(':memory:')
data={}
for i,f in enumerate(sorted(dest.iterdir())):
    assert f.suffix in ('.json','.csv','.md')
    b.inspect_sim(f)
    if f.suffix!='.md':assert f.read_bytes()==(rep/f.name).read_bytes()
    if f.suffix=='.csv':
        data[f.stem]=read(f)
        n=table(cx,f,'phase'+str(i))[0]
        assert n==len(data[f.stem])
        print(f.stem,n)
info,lim=[json.loads((dest/(x+'.json')).read_text()) for x in ('时钟','边界')]
assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
assert sha(timing.LIB)==info['lib'] and info['parent']==PIN
assert sha(ROOT/'Tools/p30w_motion/s2r_firstdiv/time_bound.py')==lim['source']
assert sha(B/'同起点/输出.csv')==lim['prior']
for path,h in info['inputs'].items():assert sha(clock_b.BASE/path)==h
for path,h in info['prior'].items():assert sha(ROOT/path)==h
for x,n in {**info['rows'],**lim['rows']}.items():assert len(data.get(x,[]))==n
assert len(data['逐拍'])==5778 and len(data['取样'])==135
for group in data['整组']:
    rows=[x for x in data['逐拍'] if x['group']==group['group']]
    assert len(rows)==int(group['ticks'])
    for key,step in [('packet',5),('nominal',10**7)]:
        assert np.all(np.diff([int(x[key]) for x in rows])==step)
    assert all(x['fire']==x['leg'] and x['walking']==x['measured'] for x in rows)
    assert all(int(x['cmd'])<int(x['nominal'])-1450000 for x in rows)
    assert all(int(x['cmd'])==int(x['observed_cmd']) for x in rows)
assert sum(int(x['leg']) for x in data['逐拍'])==2896
assert sum(int(x['mid']) for x in data['换拍'])==11
assert all(x['axes']=='16' and x['until_packets']=='10' for x in data['换拍'])
for x in data['取样']:
    assert int(x['offset_min_ns'])<=0<=int(x['offset_max_ns'])
    if x['guard_us']=='1450':
        assert all(int(x[k])==0 for k in ('index_diff','profile_diff','mode_error','fire_error','enter_tick','exit_tick'))
for x in data['时序']:
    assert x['other_ff']==x['off_grid']
assert len(data['轮位'])==sum(int(x['n']) for x in data['轮位匹配'])
for v in data['轮位匹配']:
    assert int(v['n'])>=int(v['possible'])>=int(v['best'])>=int(v['lag1450'])
old={(x['clip'],x['ms']):x for x in read(B/'同起点/输出.csv')}
for r in data['界限']:
    x=old.get((r['clip'],r['ms']))
    if x:
        assert r['raw']==x['raw'] and r['prior_pred']==x['pred']
        assert math.isclose(float(r['floor']),max(float(x[r['kind']])-float(r['upper']),0))
    else: assert r['error']==r['floor']==''
print('tables',len(data),'rows',sum(map(len,data.values())),'byte replay, SQLite, inspect_sim, inputs and clock checks OK')
for lag in [0,1400,1450,1500,2000]:
    rows=[v for v in data['取样'] if v['clock']=='fixed' and int(v['guard_us'])==lag]
    print('guard',lag,'SE2 mismatched ticks',sum(int(x['value_diff']) for x in rows),'mode mismatches',sum(int(x['mode_error']) for x in rows))
print('lag1450',sum(int(v['lag1450']) for v in data['轮位']),'any',sum(int(v['possible']) for v in data['轮位']))
from s2r_firstdiv.time_bound import maximum
import json
at={v['channel']:v for v in data['局部'] if v['clip']=='B04'}
j,m=at['joint'],at['MIT']
slices=[(0,int(j['prior'])),(int(j['at']),int(m['prior'])),(int(m['at']),2*10**18)]
seen=0
for (a,z),counts in zip(slices,[(25,13,25),(364,176,309),(93,0,93)]):
    rows=[x for x in data['轮位'] if x['clip']=='B04' and a<int(x['prev']) and int(x['mit'])<z]
    ranges=[[json.loads(interval) for interval in r['ranges'].split('|') if interval] for r in rows]
    n,best=maximum(ranges)
    observed=len(rows),sum(r['slot']=='4' for r in rows),n
    assert observed==counts
    print('B04',a,z,'n,off,best',observed,'lag_ns',best)
    seen+=len(rows)
assert sum(x['clip']=='B04' for x in data['轮位'])-seen==2
for c in ['fixed','history']:
    print(c,'worst switch ms',max(max(abs(float(x[k])) for k in ['delta_on_ms','delta_off_ms']) for x in data['取样']
        if x['guard_us']=='1450' and x['clock']==c))
print('edge windows, even/extra/reset', [sum(int(x[k]) for x in data['换拍']) for k in ('even_miss','extra_miss','reset_miss')])
