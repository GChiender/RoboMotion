"""Reduce native unit evidence and compare replay checkpoints."""
import csv
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parent
result=[]
for f in sorted((root/'unit_tests/view/evidence').glob('*/run.json')):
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
assert [r['executed'] for r in result if r['phase']=='regression']==[6,11]
assert [r['assertion_failures'] for r in result if r['phase']=='red']==[1,1]
log=(root/'verify.log').read_text()
assert 'MATCH view' in log
sizes=[int(x) for x in re.findall('PASS (\\d+) 1152 states, no page errors or external requests',log)]
assert sizes==[1440,390,1024,768,320]
print(json.dumps(dict(units=result,viewports=sizes,states_per_size=1152,simulated=True,
                  external_requests=0,page_errors=0,offline=True,device=False),indent=2))
