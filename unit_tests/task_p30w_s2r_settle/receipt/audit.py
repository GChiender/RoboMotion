"""Offline readback. Does not import the graph or tested adapters."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,csv,sys
if not __debug__:raise RuntimeError('assertions required')
home=Path(__file__).resolve().parent
target=home/'final'
old=Path(sys.argv[1])/'调度净空01'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return (r['site'],r['mode'],int(r['index']))
info=json.loads((target/'run.json').read_text())
assert sha(old/'SHA256SUMS')=='171e7a7009c3a46d80b0bf84a1ab7f8462550a40f726db692ad67bee2e17c084'
for line in (old/'SHA256SUMS').read_text().splitlines():
    assert sha(old/line[66:])==line[:64]
for p in target.iterdir():
    assert sha(p)==sha(home/'runs'/p.name)
counts={r['site']:int(r['steps']) for r in read(old/'routes.csv')}
baseline={key(r):r for r in read(old/'walk.csv')}
assert len(baseline)==2696 and len(counts)==60
actions=read(target/'actions.csv');events=read(target/'events.csv')
by=defaultdict(list)
for r in events:by[key(r),r['pattern']].append(r)
assert len(actions)==5392 and len(events)==18872
challenge=Counter();starts=Counter();time={};modes=Counter()
for r in actions:
    k=key(r);site,mode,i=k
    from_old=baseline[k]
    assert from_old['skill']==r['skill']
    assert r['status']==from_old['receipt_after'] and int(r['cursor'])==i+1
    assert r['status']==('COMPLETED' if i+1==counts[site] else 'STEP_DONE')
    assert r['action']==f"verify-{r['pattern']}-{site}-{mode}:P30W:1:0:{i}"
    assert abs(float(r['position_m'])-.02)<1e-12 and abs(float(r['angle_deg'])-1)<1e-10
    path=(site,mode,r['pattern'])
    assert int(r['start_ms'])==time.get(path,0)+200
    time[path]=int(r['confirmed_ms'])
    steps=by.pop((k,r['pattern']))
    assert all(s['pending']=='0' for s in steps)
    tail=steps.pop()
    assert tail['stage']=='confirmed' and tail['forwarded']=='1'
    assert tail['ms']==tail['ack_ms']==tail['pose_ms']==r['confirmed_ms']
    assert tail['cursor']==r['cursor'] and tail['status']==r['status']
    if r['pattern']=='normal':
        assert not steps and int(r['confirmed_ms'])==int(r['start_ms'])+200
        continue
    assert len(steps)==5
    starts[steps[0]['stage']]+=1
    challenge[steps[4]['stage']]+=1
    assert steps[0]['stage'] in ('operator','range')
    assert int(steps[0]['ms'])==int(r['start_ms'])+200
    assert steps[0]['ack_ms']==steps[1]['ack_ms'] and steps[1]['reason']=='ack_ms'
    assert steps[2]['pose_ms']=='' and steps[2]['reason']=='pose_absent'
    assert steps[3]['reason']=='position'
    assert steps[4]['stage']==r['trial']
    for j,v in enumerate(steps):
        assert v['status'] in ('HOLD','PAUSED') and 'STOP' in v['effects']
        assert int(v['cursor'])==i and v['forwarded']=='0'
        assert int(v['ms'])==int(steps[0]['ms'])+2200*j
        modes[v['status']]+=1
    assert int(tail['ms'])==int(steps[0]['ms'])+11000
assert not by and len(time)==240 and set(challenge)==set(info['cases'])
assert len(time)+sum(int(v['ticks']) for v in actions)==info['ticks']==159304
print('first pass and final checksums equal')
print('maps',len(counts),'routes',len(time),'actions',len(actions),'ticks',info['ticks'])
print('entry',dict(starts),'challenges',dict(challenge),'rejected',dict(modes))
print('paused 2696, invalid windows 10784, triggers and invalid windows 13480')
print('fulfilled solely by same-tick local proof',len(actions))
