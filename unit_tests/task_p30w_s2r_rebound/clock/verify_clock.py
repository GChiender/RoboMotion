"""Independent arithmetic and regression checks on the published experiment."""
import csv,json,re
from collections import Counter
from hashlib import sha256
from pathlib import Path

HOME=Path(__file__).resolve().parent
OUT=HOME/'正式'


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def record(folder):
    log=folder/'stderr.log'
    txt=log.read_text()
    info=json.loads((folder/'run.json').read_text())
    hit=re.search(r'^Ran (\d+) tests?',txt,re.M)
    n=int(hit.group(1)) if hit else 0
    phase=info['phase']
    rc=info['returncode']
    if n==0:
        assert phase=='red' and rc and 'ImportError: Start directory is not importable:' in txt
        kind='runner_error'
    else:
        assert ' ... skipped ' not in txt and 'ERROR:' not in txt
        if phase=='red':
            assert 'AssertionError:' in txt and 'FAILED (failures=1)' in txt and rc==1
            kind='red'
        else:
            assert rc==0 and txt.strip().endswith('OK')
            kind=phase
    return dict(kind=kind,n=n,utc=info['started_utc'],sha256=sha256(log.read_bytes()).hexdigest(),
                path=str(folder.relative_to(HOME)))


def verify():
    origin=json.loads((OUT/'来源.json').read_text())
    base=HOME.parents[2]
    assert all(sha256((base/name).read_bytes()).hexdigest()==digest
               for name,digest in origin['files'].items())
    x=read('延迟组合')
    assert len(x)==len({(r['initial'],r['pattern'],r['method'],r['lag']) for r in x})==1866
    for r in x:
        initial,lag=int(r['initial']),int(r['lag'])
        n={'unchanged':1,'flip':301,'brief':45150}[r['pattern']]
        limit=0 if r['method']=='atomic' else 100
        proposed=int(lag<=limit)
        if r['pattern']!='unchanged':
            proposed=0 if r['method']!='review' or lag>limit else (
                lag if r['pattern']=='flip' else lag*(lag-1)//2)
        assert (int(r['total']),int(r['hold']),int(r['go']),int(r['replan']))==(
            n,n-proposed,proposed*(1-initial),proposed*initial)
    limits=read('失效边界')
    assert len(limits)==303
    for r in limits:
        should=int(r['ms']) if r['case']!='truthfully_old' else 0
        assert int(r['blocked_go'])==should
    steps=read('重试汇总')
    assert len(steps)==98 and len(read('重试'))==335
    for r in steps:
        timeout=r['case'] in ('never','revoke_last') or int(r['lag'])>100 or int(r['up'])>200
        expected= -1 if timeout else {'stable':0,'closure':3400,'transient':2600,'missed':1800}.get(r['case'],1000)
        assert int(r['wait_to_review'])==expected
    summaries=read('工单统计')
    rows=read('异步复核')
    assert len(rows)==3600 and len(summaries)==24
    for r in summaries:
        limit=0 if r['method']=='atomic' else 100
        supported=int(r['lag'])<=limit
        assert int(r['grant_matches'])==(118 if supported else 0)
        assert int(r['diff'])==(0 if supported else 270)
        assert int(r['matched'])==(150 if supported else 30)
        assert int(r['total_gap_ms'])==(414400 if supported else 0)
    delivery=[x for x in rows if x['method']=='owner' and x['lag']=='50']
    assert Counter((x['mode'],int(x['delay_if_matched_ms'])) for x in delivery)=={
        ('stable',0):30,('blink',3400):30,('late',5800):28,('late',-1):2,('reopen',5000):30,('stale',-1):30}
    for x in rows:
        if x['method']=='owner':
            assert x['audited']==x['matched_grant']
    faults=read('交接干预')
    assert len(faults)==118*9
    assert sum(int(x['trials']) for x in faults if x['condition']!='clean')==8*(30+88*13)==9392
    assert all(int(x['passed'])==int(x['condition']=='clean') for x in faults)
    checks=[record(d) for d in sorted((HOME/'unit_tests/clock/evidence').iterdir())]
    assert checks[-2]['kind']=='green' and checks[-2]['n']==43
    assert checks[-1]['kind']=='regression' and checks[-1]['n']==42
    assert Counter(x['kind'] for x in checks)['red']==5
    report=dict(unit=dict(passed=43,executed=43,failures=0,errors=0,skips=0,rate=1),
                regression=dict(passed=42,executed=42,failures=0,errors=0,skips=0,rate=1),
                history=checks)
    file=HOME/'evidence.json'
    if file.exists():assert report==json.loads(file.read_text())
    else:
        with file.open('x') as dst:json.dump(report,dst,indent=2)
    print('unit 43/43, regression 42/42, real assertions red 5, one runner configuration error retained')
    print('timing, intervention, retry and recorded handoff arithmetic verified')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions disabled')
    verify()
