"""Independent spot and full-population checks. Never modifies original captures."""
import sys,json,sqlite3,math,collections
from pathlib import Path
from s2r_frontier.bundle import table
from s2r_impact.archive_local import b
from s2r_hipphase.source import read,sha
from s2r_transfer.sessions import SHA,URDF,BASE
from s2r_contactbias import phase_run as run
root=Path(__file__).resolve().parent
folder=root/'正式'
replica=Path(sys.argv[1]) if len(sys.argv)>1 else root/'重算'
q=Path(run.__file__).parent
proof=json.loads((folder/'摘要.json').read_text())
note=json.loads((folder/'事后.json').read_text())
src=json.loads((folder/'来源.json').read_text())
assert __debug__ and SHA==proof['urdf']==sha(URDF) and sha(run.OLD.parent/'SHA256SUMS')==src['parent']
assert note['source']==sha(q/'phase_post.py') and note['note']==sha(root/'后验.md')
assert proof['stats']==sha(q/'phase_stats.py')
for k,v in src['hashes'].items():assert sha((q if k.endswith('.py') else root)/k)==v
files={k:v for w in src['cases'].values() for k,v in w.items()}
for path,h in files.items():assert sha(BASE/path)==h
for p in sorted(folder.iterdir()):
    assert p.suffix in ('.json','.csv','.md')
    b.inspect_sim(p)
    if p.suffix!='.md':assert p.read_bytes()==(replica/p.name).read_bytes()
print('原始文件',len(files),'逐字节复验通过')
cx=sqlite3.connect(':memory:')
d={}
for i,(k,n) in enumerate(dict(**proof['rows'],事后=note['rows']).items()):
    p=folder/(k+'.csv')
    d[k]=read(p)
    assert table(cx,p,'phase'+str(i))[0]==len(d[k])==n
    print(k,n)
assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
assert sum(map(len,d.values()))==24824
cut={(r['clip'],r['seed_ns']):r for r in d['切点']}
assert len(cut)==440 and collections.Counter(x['shift'] for x in cut.values())==dict(zip(('0','150','300','450'),(114,112,108,106)))
for r in cut.values():
    assert 119<float(r['prefix_ms'])<121
    assert r['group']==(r['height'] if r['mode']=='walk' else r['mode'])
old={(r['clip'],r['seed_ns'],r['arm']):r for r in read(run.OLD/'延伸/摘要.csv') if r['arm'] in ('four','gap120')}
for r in d['轨迹']:
    if r['shift']=='0':
        ref=old.pop((r['clip'],r['seed_ns'],r['arm']))
        assert all(ref[x]==r[x] for x in ('history','command','trace','vx','vy','vz'))
assert not old
prior={(r['clip'],r['seed_ns'],r['arm'],r['ms']):r for r in read(run.OLD/'延伸/长窗.csv') if r['arm'] in ('four','gap120') and r['skip']=='0'}
parts=collections.defaultdict(list)
cl={}
for r in d['分段']:
    assert all(math.isfinite(float(r[k])) for k in r if k not in ('cohort','clip','arm'))
    for names in [('common','left','front','diagonal'),('hip_FL','hip_FR','hip_RL','hip_RR')]:
        v=sum(float(r[k])**2 for k in names)
        assert math.isclose(v/(4 if 'hip_FL' in names else 1),float(r['hip'])**2,rel_tol=1.e-10)
    key=r['clip'],r['seed_ns'],r['arm']
    if r['shift']==r['lo']=='0':
        prior_row=prior.pop((*key,r['hi']))
        assert all(math.isclose(float(prior_row[k]),float(r[k]),abs_tol=1.e-12) for k in ('hip','leg8','wheel','tilt','gyro','worst'))
    if int(r['hi'])-int(r['lo'])==40:parts[key].append(r)
    if r['lo']=='0' and r['hi']=='480':cl[key]=r
assert not prior and len(parts)==len(cl)==880
for key,row in cl.items():
    vals=parts[key]
    assert len(vals)==12
    for f in ('hip','gyro','wheel','tilt'):
        n='j_n' if f in ('hip','wheel') else 'i_n'
        assert sum(int(r[n]) for r in vals)==int(row[n])
        sq=sum(int(r[n])*float(r[f])**2 for r in vals)/int(row[n])
        assert math.isclose(sq,float(row[f])**2,rel_tol=1.e-10)
for r in d['片内']:
    if r['clip']!='all' or r['method']!='group' or r['lo']!='0' or r['hi']!='480':continue
    a=collections.defaultdict(list)
    for k,v in cut.items():
        if r['cohort']==v['cohort'] and r['shift'] in ('-1',v['shift']):
            a[k[0],v['group']].append(float(cl[*k,'gap120']['hip'])**2)
    shared=[clip for clip,label in a if label=='switch' and (clip,'sustained') in a]
    assert len(shared)==int(r['paired'])
    for label in ('switch','sustained'):
        if not shared:assert not r[label]
        else:
            values=[sum(a[c,label])/len(a[c,label]) for c in shared]
            assert math.isclose(sum(values)/len(values),float(r[label])**2,rel_tol=1.e-10)
for r in d['事后']:
    f=float(parts[r['clip'],r['seed_ns'],'gap120'][int(r['lo'])//40]['sim_diag_N'])
    v=float(r['mean_mm'])
    assert f==float(r['sim_diag_N'])
    for k,threshold in [('sim_vs_bin',0),('strong',50)]:
        assert r[k]==('unclear' if abs(f)<=threshold or abs(v)<5 else 'same' if f*v>0 else 'opposite')
print('SQLite 24824 行、轨迹 228、累计对照 912、片内配对、能量守恒和事后分类核验通过')
