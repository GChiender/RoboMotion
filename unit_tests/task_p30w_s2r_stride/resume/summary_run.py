"""Reduce native unit evidence and compare replay checkpoints."""
import csv
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parent
result=[]
for f in sorted((root/'unit_tests/resume/evidence').glob('*/run.json')):
    meta=json.loads(f.read_text())
    log=(f.parent/'stderr.log').read_text()
    ran=int(re.search(r'Ran (\d+) test',log).group(1))
    skip=re.search(r'skipped=(\d+)',log)
    skipped=int(skip.group(1)) if skip else 0
    executed=ran-skipped
    failures=len(re.findall(r'^FAIL: ',log,re.M))
    errors=len(re.findall(r'^ERROR: ',log,re.M))
    passed=log.count('... ok\n')
    result.append(dict(evidence=f.relative_to(root).as_posix(),phase=meta['phase'],passed=passed,
                 executed=executed,rate=passed/executed,assertion_failures=failures,
                 errors=errors,skipped=skipped,code=meta['returncode']))
    if meta['phase']!='red':
        assert meta['returncode']==0 and passed==executed and not skipped and not failures and not errors
assert [r['executed'] for r in result if r['phase']=='regression']==[11,11]
assert [r['assertion_failures'] for r in result if r['phase']=='red']==[1,1,1]
assert 'MATCH resume' in (root/'replay.log').read_text()
reports=json.loads((root/'isolated.json').read_text())
assert reports['workers']==36 and reports['frames']==210 and not reports['device']
assert all(s['same_sqlite'] for c in reports['cases'] for s in c['segments'])
def rows(name):
    with (root/'正式'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
cases=rows('中断.csv')
cycles=rows('代次.csv')
def total(records,n):return sum(int(row[n]) for row in records)
print(json.dumps(dict(units=result,observations=total(cases,'events'),missions=len(cases),restarts=len(cycles),
    before_stop=len(cycles)-total(cycles,'stopped'),disconnected=len(cycles)-total(cycles,'connected'),
    reconnected_at_restart=sum(int(row['connected'])-int(row['prior_connected']) for row in cycles),
    post_restart_frames=total(cases,'review_frames'),matched=total(cases,'id_matches'),
    permits=total(cases,'permits'),new_receipts=total(cases,'new_receipts'),executions=total(cases,'executions'),
    duplicate_probes=total(cycles,'duplicates'),rejected_conflicts=total(cycles,'conflicts'),
    rejected_feedback=total(cycles,'feedback_blocked'),probe_writes=total(cycles,'probe_writes'),
    matched_against_prior=len(cases),isolated_processes=reports['workers'],isolated_frames=reports['frames'],
    scope='offline only, fixture providers, no control, no hardware, no network'),indent=2))
