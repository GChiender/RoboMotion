import sys,csv,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('assertions required')
root=Path(sys.argv[1])
def rows(n):
    with (root/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
count={r['site']:int(r['steps']) for r in rows('routes')}
assert len(count)==60 and sum(count.values())==1348
events=defaultdict(list)
key=lambda r:(r['site'],r['mode'],r['case'],r['fault'])
for r in rows('events'): events[key(r)].append(r)
cases=rows('cases')
assert len(cases)==len(events)==6360
stages={'enqueue','start','running','receipt','next'}
n=0
for r in cases:
    rows_=events[key(r)]
    assert rows_[-1]==r
    if r['case'] in stages:
        assert r['status']=='HOLD' and r['proof']==r['fault'] and r['consulted']=='0'
        assert 'STOP' in r['effects'] and 'EXECUTE' not in r['effects'] and 'RESUME' not in r['effects']
        assert int(r['cursor'])==int(r['case']=='next')
        assert int(r['pending'])==int(r['case']=='receipt')
        n+=1
    if r['case']=='complete':
        assert int(r['cursor'])==count[r['site']] and r['status']=='COMPLETED'
        assert r['selected']==('local_script' if r['mode']=='hybrid' else 'gpt_script')
    if r['case'] in ('conflicting','disconnect','interrupted'):
        assert r['status']=='REVIEW' and 'STOP' in r['effects'] and 'ALERT' in r['effects']
    if r['case']=='reset':assert r['ms']=='3800'
assert n==4800
walk=rows('walk')
assert len(walk)==2696
for mode in ('hybrid','gpt'):
    q=[r for r in walk if r['mode']==mode]
    assert Counter(x['site'] for x in q)==Counter(count)
    for x in q:
        assert x['attempts']==('TIMEOUT|OK' if mode=='hybrid' else 'OK')
        for k in ('start','receipt'):
            assert x[k+'_status']=='HOLD' and int(x[k+'_confirmed_ms'])-int(x[k+'_ms'])==2200
        assert x['start_after']=='ACCEPTED'
        assert x['receipt_after']==('COMPLETED' if int(x['index'])+1==count[x['site']] else 'STEP_DONE')
print(len(events),'cases',n,'denied',sum(map(len,events.values())),'graph ticks')
print(len(walk),'actions',2*len(walk),'denied and recovered',24*len(walk)+120,'walk ticks')
