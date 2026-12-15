"""Make a portable summary and seal the delivered artifacts only."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib,json,re

folder=Path(__file__).resolve().parent
root=folder.parents[2]
scripts=root/'Tools/p30w_motion/s2r_reserve'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
tests=[]
for name in ['red','green','regression','regression2','scene','budget']:
    d=Path((folder/(name+'.log')).read_text().strip())
    event=json.loads((d/'run.json').read_text())
    status=(d/'stderr.log').read_text()
    n=int(re.search(r'Ran (\d+) tests?',status)[1])
    result=status.strip().splitlines()[-1]
    if name!='red' and result!='OK':
        raise ValueError(result)
    tests.append(dict(stage=name,n=n,result=result,relative=str(d.relative_to(folder)),start=event['started_utc'],end=event['finished_utc']))

def count(n):
    return dict(executed=n,passed=n,rate=1.,failures=0,errors=0,skips=0)

if not (folder/'check.log').read_text().strip().endswith('MATCH'):
    raise ValueError('source replay')
summaries=[json.loads((p/'汇总.json').read_text()) for p in [folder/'正式',folder/'正式/优先']]
sources=sorted(scripts.glob('fast_*.py'))
summary=dict(created=datetime.now(timezone.utc).isoformat(),unit=count(tests[3]['n']),
    regression=count(sum(t['n'] for t in tests[-2:])),tests=tests,reference=summaries[0]['historic'],
    pairs_per_arm=576,arms=8,views=9216,not_independent=True,clock_transitions=18400,
    per_arm=[dict(group=i,arm=k,**v['checks'],service_ms=v['times']['service_ns'],
                 first_alarm_ms=v['times']['positive'],under50=v['times']['below50'],
                 received_bridged=v['profiles']['received']['bridged']) for i,s in enumerate(summaries) for k,v in s['arms'].items()],
    validation='D 4473-5048 frozen JPEG and V10 output checks. Two ABBA runs, CPU source replay byte-identical. Independent prefix-maximum queue.',
    fixes=['keep non-strict D 4481 for timing only','prioritize early warnings in a second ABBA run'],
    limits='One workstation, one clip. No board inference, clearance, new training, robot or deployment claims.',
    source={p.name:sha(p) for p in sources})
(folder/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
files=sources+[p for p in folder.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and
               not any(x.startswith('replay.') and x!='replay.sh' for x in p.relative_to(folder).parts)]
(folder/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in sorted(files)))
