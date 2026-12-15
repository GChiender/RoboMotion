from pathlib import Path
from collections import Counter
import numpy as np,json,sqlite3,sys,math
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_legspeed.vel_capture import read,sha,BASE,ROOT,HOME
F='ea482a70b0a12356164be493e0c440522aa981c23a60cbfc054a98eb79b39f61'
dest=HOME/'正式'
rep=Path(sys.argv[1]) if len(sys.argv)>1 else HOME/'重算'
assert __debug__ and sha(dest/'冻结.json')==F
cx=sqlite3.connect(':memory:')
data={}
for i,f in enumerate(sorted(dest.iterdir())):
    assert f.suffix in ('.md','.csv','.json')
    b.inspect_sim(f)
    if f.suffix!='.md':assert (rep/f.name).read_bytes()==f.read_bytes()
    if f.suffix=='.csv':
        data[f.stem]=read(f)
        n=table(cx,f,'velocity'+str(i))[0]
        assert len(data[f.stem])==n
        print(f.stem,n)
for prefix in ('B','CD'):
    doc=json.loads((dest/(prefix+'来源.json')).read_text())
    assert doc['frozen']==F
    for name,h in doc['inputs'].items():assert sha(BASE/name)==h
    for name,h in doc['dependencies'].items():assert sha(ROOT/name)==h
    for name,n in doc['rows'].items():assert len(data[name])==n
    for x in data[prefix+'状态']:
        assert x['err_nonzero']==x['wheel_same']==x['false_hits']=='0' and x['heart_n']=='1'
        assert int(x['match'])==int(x['predicted'])==int(x['triples'])*3
        assert int(x['leg_same'])-int(x['match'])==int(x['miss'])==(32 if x['clip']=='D1L' else 0)
    for row in data[prefix+'码格']:
        assert row['q_gcd'] in ('25','') and row['v_gcd']==('130' if 'foot' in row['axis'] else '30')
    for x in data[prefix+'逐轴']:
        if x['status']=='ok':
            assert int(x['n'])>=60 and float(x['lo'])<=float(x['delay_ms'])<=float(x['hi'])
            assert float(x['zero'])+1e-12>=float(x['min_rms'])
assert len(data['两拍'])==78
print('first/second',Counter((r['first_repeat'],r['second_repeat'],r['between'],r['any_axis']) for r in data['两拍']))
print('extra phase',Counter((r['span'],r['phase']) for r in data['其他相位']))
for v in data['迁移汇总']:
    matches=[x for x in data['CD迁移'] if x['status']=='ok' and all(x[f]==v[f] for f in ('batch','group','window','selection'))]
    assert len(matches)==int(v['valid'])
    if matches:
        for k in ('zero','unit_model','shift_only','joint_model','shift_4','shift_8'):
            assert math.isclose(float(v[k]),math.sqrt(sum(float(x[k])**2 for x in matches)/len(matches)))
events=[x for k in ('B重复','CD重复') for x in data[k] if x['held']=='3']
assert len(events)==125 and all(r['axes_after']=='12' for r in events)
for key in ('old_ms','span_ms','projected_ms'):
    print(key,np.percentile([float(x[key]) for x in events],[0,50,100]))
for key in ('min_dt','max_dt','board_hz','mit_jumps'):
    print(key,np.percentile([float(x[key]) for z in ('B状态','CD状态') for x in data[z]],[0,100]))
assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
print('tables',len(data),'rows',sum(len(v) for v in data.values()),'inspect_sim, SQLite, inputs, replay OK')
