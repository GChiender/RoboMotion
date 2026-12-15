"""Check current results including the immutable database and the offline-only boundary."""
from contextlib import closing
from pathlib import Path
import hashlib,sqlite3,csv,json,sys

a=Path(__file__).resolve().parent
u=a.parents[2]/'Tools/p30w_motion/s2r_still'
def load(f):return json.loads(f.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def db(f):return closing(sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True))


def suites():
    lines=(a/'regression-verified.log').read_text().splitlines()
    cases={}
    for i in range(0,len(lines),4):
        label,d=lines[i].split()
        path=Path(d)
        meta=load(path/'run.json')
        rows=(path/'stderr.log').read_text().splitlines()
        assert rows[-1]=='OK' and meta['phase']=='regression' and meta['returncode']==0
        assert label not in cases and rows[-3].split()[1]==lines[i+1].split()[1]
        cases[label]=int(rows[-3].split()[1])
    assert list(cases)==(a/'suites.txt').read_text().splitlines()
    assert len(cases)==256 and sum(list(cases.values())[:252])==3465
    for group in ["real","pose","brake"]:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert sha(Path(f))==h
        assert cases['task_p30w_s2r_still/'+group]>0
    return cases


def local():
    from s2r_still import agent,rating,experiment,compare
    from s2r_lighting import agent as old
    root=agent.BASE
    for part in ('pose','real','brake'):
        source=(a.parent/'brake/verify.log' if part=='brake' else a/f'复算{part}.log')
        assert source.read_text().strip().splitlines()[-1].startswith('MATCH '+part)
    assert (a/'基线核查.log').read_text().strip().endswith('MATCH control 2')
    assert (a/'浏览器.log').read_text().splitlines()==[f'{w} MATCH 2 + 32' for w in (1440,390,1024,768,320)]
    assert agent.fleet()==load(a/'调度.json')
    assert agent.inspect('驻停后向','W106')==load(a/'对照.json')
    assert (a/'驻停对照.html').read_text()==compare.render(load(root/'核验/复盘.json'))
    for key,h in load(root/'核验/配对.json')['files'].items():
        assert sha(root/'核验'/key)==h
    details={}
    for g in experiment.GROUPS:
        label='驻停'+g
        rows=agent.read(label)
        assert (a/('核对'+g+'.log')).read_text().strip().splitlines()[-1]=='MATCH '+g+' 32 96 0 32'
        spec=experiment.plan(g,rating.profile(g))
        assert spec==load(root/g/'设计.json') and not spec['device']
        assert [[r['batch'],r['site'],r['kind']] for r in rows]==[j[:3] for j in spec['jobs']]
        for r in rows:
            f=root/r['source']
            assert sha(f)==r['trace'] and sha(f.with_name('review.json'))==r['log']
            assert sha(f.parent.parent/'case.json')==r['case_sha'] and sha(f.parent.parent/'monitor.npz')==r['monitor']
            assert sha(experiment.OLD/r['source'])==r['reference']
            d=next(p for p in f.parents if p.name=='lookout')
            assert sha(d/'mask/alert'/(r['site']+'-rgb.npz'))==r['rgb']
            for k in ('stand','raw','correction'):
                assert sha(d/(r['site']+'-'+k+'.npz'))==r[k]
            details[label,r['site']]=agent.detail(r)
    assert len(details)==96 and all(v['patrol_ok'] for v in details.values())
    paths=sorted(a.glob('*复跑.log'))
    assert len(paths)==4
    def check(item):
        data=item.copy()
        group=data.pop('group')
        assert data.pop('reproduced') and not data['authorized'] and not data['device']
        photos=data.pop('receipts')
        if group.startswith('改线'):
            previous=old.inspect(group,data['site'])['missions'][0]
            assert previous==data
            ref=experiment.OLD
        else:
            assert data==details[group,data['site']]
            ref=root
        votes=read(ref/'核验'/(group[2:]+'签收.csv'))
        assert list(map(agent.stringify,photos))==[p for p in votes if p['site']==data['site'] and p['batch']==data['batch']]
    for p in paths:check(json.loads(p.read_text().splitlines()[-1]))
    for name,rc,state,keys,remaining in [
            ('完成',0,'COMPLETED',['驻停单穿/W105','驻停单穿/W112'],[]),
            ('中止',3,'REVIEW',['改线后向/W106'],['改线空场/W101'])]:
        q=load(a/(name+'.json'))
        for ext in (".rc",".json"):assert sha(a/("签收"+name+ext))==sha(a/(name+ext))
        assert int((a/(name+'.rc')).read_text())==rc and q['state']==state
        assert not q['device'] and not q['authorized'] and q['remaining']==remaining
        assert [it['job'] for it in q['runs']]==keys
        for row in q['runs']:
            data=row['evidence']
            check(data)
            assert row['matched'] and row['passed']==data['patrol_ok'] and data['trace']==row['trace']
    with db(a/'巡检.sqlite3') as cx:
        def one(q):return cx.execute('select '+q).fetchone()
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert one('count(*),count(distinct grid_cm),count(distinct shape_sha256),count(distinct family) from jointpatrol_worlds')==(396,396,396,107)
        assert one('count(*),count(distinct site),count(distinct family),sum(device) from still_patrol')==(96,32,8,0)
        assert one('sum(old_pass),sum(complete),sum(qualified),sum(unknown),sum(exact_frames),sum(restarts),sum(hip_ticks),sum(filter_ticks) from still_patrol')==(91,96,96,0,854036,64,1016,3712)
        assert one('sum(frames),sum(arrived),sum(observed),sum(pending),sum(terminal_only) from still_patrol')==(427018,426916,426833,102,83)
        assert one('count(*),sum(accepted),sum(alarm_signed),sum(pending) from still_stations')==(288,288,0,0)
        assert one('count(*),sum(comparison),sum(rear_check),min(cmd_zero_ms),max(cmd_zero_ms) from still_back')==(32,32,32,180,180)
        assert one('count(*),sum(strict500) from still_front')==(32,32)
        assert one('count(*),sum(new_trace=old_trace) from still_comparison')==(96,55)
        assert one('count(*),sum(previously_passed=3),sum(passed=3) from still_fleet')==(32,27,32)
        assert one("count(*),sum(shared_ok),sum(bins),sum(shared_bins) from still_holds where phase='new'")==(32,6,0,0)
        assert one("sum(bins),sum(shared_ok) from still_holds where phase='old'")==(34,29)
        assert one("count(*) from still_c184")==(19,)
        assert one('count(*) from still_all where device<>0')==(0,)
    return dict(jobs=len(details),reproduced=len(paths),queue_executions=3,device=False)

def report():
    local();tests=suites()
    for g in ('空场','单穿'):
        assert (a/f'联合{g}.log').read_text().strip().splitlines()[-1]==f'MATCH both {g} 32 '+sha(a/'姿态'/g/'回执.json')
    rec=load(a/'回读.json')
    inv=load(a/'备份目录.json')
    assert inv['batches']==55 and not inv['remote_uploaded'] and not rec['remote_uploaded']
    assert inv['sha256']==sha(a/'备份目录.sqlite3')
    assert rec['index_sha256']==load(a/'锚点.json')['index_sha256']
    assert rec['files']==rec['restored_paths']==142521+rec['new_paths'] and rec['restored_trees']==42 and rec['rebuilt_pages']==25
    assert rec['sqlite_sha256']==sha(a/'巡检.sqlite3')
    with db(a/'备份目录.sqlite3') as cx:
        assert cx.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert cx.execute('SELECT files,bytes FROM batches WHERE id=?',(rec['version'],)).fetchone()==(rec['unique_objects']+1,rec['local_bytes_including_index'])
        assert cx.execute('SELECT count(*) FROM batches').fetchone()==(55,)
        for kind in ('payload','manifest'):
            r=inv[kind]
            assert cx.execute('SELECT count(*),sum(uses),sum(bytes),sum(uses*bytes) FROM copies WHERE kind=?',(kind,)).fetchone()==tuple(r[k] for k in ('unique','references','bytes','logical_bytes'))
    assert rec['still_page']==sha(a/'驻停对照.html')
    obj=load(u/'项目目标.json')
    assert obj['scope']=='simulation_only' and not obj['deployment_authorized'] and obj['status']=='in_progress'
    return dict(device=obj['device'],simulation_only=True,tests=sum(tests.values()),automated_suite_count=len(tests),
              new=sum(tests.values())-3465,old=3465,passed=sum(tests.values()),failed=0,errors=0,skipped=0,tests_passed=tests,
              verification=obj['evaluation']['still_20261213'],restored=rec,inventory=inv,limitations=obj['limits'][-3:])
if __name__=='__main__':
    if len(sys.argv)>1:print('validated',local())
    else:print(json.dumps(report(),indent=2,ensure_ascii=False))
