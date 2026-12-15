"""Verify archived epoch tests and the existing related regression receipts."""
from hashlib import sha256
from pathlib import Path
import re,json

HOME=Path(__file__).resolve().parent
def receipt(folder):
    log=folder/'stderr.log'
    text=log.read_text()
    run=json.loads((folder/'run.json').read_text())
    n=int(re.search(r'^Ran (\d+) tests?',text,re.M).group(1))
    assert 'ERROR:' not in text and ' ... skipped ' not in text and n>0
    if run['phase']=='red':
        assert run['returncode']==1 and 'AssertionError' in text and 'FAILED (failures=1)' in text
    else:assert run['returncode']==0 and text.strip().endswith('OK')
    return dict(phase=run['phase'],path=str(folder.relative_to(HOME.parent)),
                n=n,utc=run['started_utc'],log_sha=sha256(log.read_bytes()).hexdigest())

def verify():
    evidence=[receipt(d) for d in sorted((HOME/'unit_tests/audit/evidence').iterdir())]
    assert evidence[-1]['n']==42 and evidence[-1]['phase']=='green'
    prev=(HOME.parent/'main/prev0.log').read_text().splitlines()
    inherited=[]
    for row in prev:
        if row.startswith(('task_p30w_s2r_obstruction/main ','task_p30w_s2r_obstruction/optic ')):
            item=receipt(Path(row.split()[-1]))
            assert item['phase']=='regression'
            inherited.append(item)
    assert [r['n'] for r in inherited]==[22,26]
    result=dict(executed=42,passed=42,skipped=0,failures=0,errors=0,rate=1,
                development=evidence,previous=inherited)
    path=HOME/'evidence.json'
    if path.exists():assert result==json.loads(path.read_text())
    else:
        with path.open('x') as f:json.dump(result,f,indent=2)
    print('epoch 42/42 and existing caller regression 48/48 checked')
if __name__=='__main__':verify()
