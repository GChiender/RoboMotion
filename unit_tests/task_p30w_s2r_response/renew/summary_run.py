"""Reduce native unit evidence and compare replay checkpoints."""
import csv
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parent
result=[]
for f in sorted((root/'unit_tests/renew/evidence').glob('*/run.json')):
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
assert [r['executed'] for r in result if r['phase']=='regression']==[11,11,7,12]

def checkpoints(name):
    table={}
    for line in (root/name).read_text().splitlines():
        if not line.startswith('checkpoint '):
            continue
        _,site,t,byte,logic,route,provider=line.split()
        assert (site,t) not in table
        table[site,t]=(byte,logic)
    return table

a,b=checkpoints('frozen.log'),checkpoints('replay.log')
assert 'MATCH renew' in (root/'replay.log').read_text()
assert len(a)==192 and a.keys()==b.keys()
with (root/'正式/恢复.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        k=(r['site']+'-'+r['phase'],r['duration_ms'])
        assert r['checkpoint_sha']==a[k][1]==b[k][1]
print(json.dumps(dict(units=result,logical_matches=len(a),byte_matches=sum(a[k][0]==b[k][0] for k in a),
      scope='offline only, fixture providers, no control, no hardware, no network'),ensure_ascii=False,indent=2))
