"""Check source and output identities independently of MuJoCo rerun."""
from pathlib import Path
import json,re,math
from statistics import mean
from s2r_continuum.brake_run import HERE,sha,s,read,TRAIN,TEST,ABORT,AXES
a=HERE/'正式'
def table(key):
    return read(a/(key+'.csv'))
def close(u,v):
    assert math.isclose(float(u),float(v),abs_tol=1e-8,rel_tol=1e-9),(u,v)
def load(k):
    return json.loads((a/k).read_text())
assert sha(a/'C组.csv')==load('冻结.json')['first']
assert sha(a/'C组校时.csv')==load('追加冻结.json')['training']
assert sha(HERE/'时差计划.md')==load('追加冻结.json')['plan']
for f in (HERE/'核查').glob('*.csv'):
    assert sha(f)==sha(a/f.name),f.name
for page in re.findall(r'\]\(([^)]+)\)',(a/'报告.md').read_text()):
    assert (a/page).is_file(),page
rows=table('回放')
axes=table('逐轴')
new=table('校时')
per=table('指令反馈')
tele=table('逐帧')
shifts=table('分解')
manual=table('分摊')
assert len(rows)==91 and len(axes)==1456 and len(new)==832 and len(per)==1248
assert len(tele)==1053 and len(shifts)==39 and len(manual)==312
assert len(table('校时逐轴'))==832 and len(table('分支'))==7371 and len(table('冲量'))==65
assert sum(r['status']=='aborted' for r in rows)==28
assert set(r['key'] for r in rows if r['status']=='aborted')==set(ABORT)
prior={r['key']:r for r in read(s.HERE/'正式/回放.csv') if r['mode']=='zero'}
for key in TRAIN+TEST:
    g=[r for r in rows if r['key']==key]
    assert len(g)==7 and len({r['target'] for r in g})==len({r['source'] for r in g})==1
    base,=[r for r in g if r['arm']=='base']
    assert all(prior[key][k]==base[k] for k in ('source','target','trace','sim','measured'))
    for r in g:
        assert int(r['source_joint'])<=int(r['source_imu'])<=int(r['fix'])<int(r['hold'])<=int(r['t0'])
        assert float(r['com_error'])<1.e-9
        close(float(r['pre'])+float(r['impulse']),r['post'])
        if r['arm'].startswith('align'):close(r['post'],r['goal'])
    for r in shifts:
        if r['key']==key:
            close(sum(float(r[k]) for k in ('entry','net','leg','lean','wheel','inertia')),base['err'])
    frames=[r for r in tele if r['key']==key]
    for col,ref in [('real_rate','measured'),('sim_rate','sim')]:
        z=math.degrees(sum((int(b['stamp'])-int(a['stamp']))*.5e-9*(float(a[col])+float(b[col]))
                           for a,b in zip(frames,frames[1:])))
        close(z,base[ref])
    assert max(abs(float(r['residual'])) for r in frames)<0.0004
    for r in frames:
        close(r['sim_change'],sum(float(r[k]) for k in ('FL','FR','RL','RR','residual')))
    for mode in ['all','edge']:
        for correct,arm in [('0','base'),('1','align0')]:
            rr=[r for r in new if r['key']==key and r['mode']==mode and r['correct']==correct]
            assert [int(r['mask']) for r in rr]==list(range(16))
            assert rr[0]['trace']==next(r['trace'] for r in g if r['arm']==arm)
for r in manual:
    close(sum(float(r[k]) for k in ('FL','FR','RL','RR')),float(r['all'])-float(r['base']))
first=[r for r in per if r['lo_ms']=='0' and 'foot' in r['axis']]
assert len(first)==52 and all(float(r['rms_pd5_legacy'])<float(r['rms_pd_legacy']) for r in first)
scores=table('汇总')
assert len(scores)==33
for group,keys in [('C',TRAIN),('C_nonaborted',TRAIN[:5]),('D',TEST)]:
    for arm in ['base','align0','reverse0','align80','align40']:
        cell,=[r for r in scores if r['group']==group and r['arm']==arm]
        close(cell['abs_deg'],mean(abs(float(r['err'])) for r in rows if r['arm']==arm and r['key'] in keys))
        def axis(n,b):
            return mean(float(r['rmse']) for r in axes if r['key'] in keys and r['axis']==n and r['arm']==b)
        close(cell['ratio'],max(axis(n,arm)/axis(n,'base') for n in AXES))
assert load('判定.json')['cohort']=={'C':1,'C_nonaborted':0,'D':1}
print('MATCH 13 prior trajectories, 91 intervention runs, 832 timing rows, 16 axes, 1053 IMU frames')
