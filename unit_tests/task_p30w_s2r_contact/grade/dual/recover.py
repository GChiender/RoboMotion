"""Checks the three immutable packages and each dependency using only relative paths."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


def validate(root,entry,expected):
    parts=Path(entry)
    if not entry or parts.is_absolute() or '..' in parts.parts:raise ValueError('unanchored path')
    digest=sha256((root/parts).read_bytes()).hexdigest()
    if digest!=expected:raise ValueError('changed file '+entry)


def run(visual):
    repo=Path(__file__).resolve().parents[4]
    full=Path.home()/'Workspace/RoboDog'
    for title in ['制动辨识01','制动外推01','双模型制动01']:
        folder=visual/title
        deps=json.loads((folder/'恢复清单.json').read_text())
        count=0
        for key,root in [('worktree',repo),('full',full)]:
            for name,h in deps[key].items():
                validate(root,name,h)
                count+=1
        print(title,'dependencies',count,flush=True)
        manifest=(folder/'SHA256SUMS').read_text().splitlines()
        for line in manifest:
            h,name=line.split('  ',1)
            validate(folder,name,h)
        print(title,'package',len(manifest),flush=True)
    raw=visual/'双模型制动01'
    with (raw/'逐圈.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    assert len(data)==144
    for r in data:
        validate(visual,r['trace'],r['trace_sha256'])
    for m in ('sr9','fit1'):
        for k in ('5','6','12'):
            subset=[r for r in data if r['split'].endswith('check') and r['model_name']==m and r['kd']==k]
            assert len(subset)==16
            count=sum(int(r['strict']) for r in subset)
            assert json.loads((raw/'汇总.json').read_text())['results'][m][k]['passed']==count
            print(m,k,count,'/16')
    print('OK')


if __name__=='__main__':run(Path(sys.argv[1]))
