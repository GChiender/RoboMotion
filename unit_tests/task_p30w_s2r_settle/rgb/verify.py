"""Independent CSV and clock audit. Does not import dispatch, gate, PIL or detector code."""
from collections import Counter
from pathlib import Path
import csv,json,hashlib,sys
if not __debug__:raise RuntimeError('assertions required')
p=Path(sys.argv[1]);src=p.parent/'本台图像时序01'
def rows(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def jsonl(f):return [json.loads(v) for v in f.read_text().splitlines()]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
hist=jsonl(src/'full.jsonl');origin=hist[0]['ready_ns'];step=20_000_000
meta=json.loads((p/'source.json').read_text());ctrl=json.loads((p/'controls.json').read_text())
def tick(at):return max(0,(at-origin+step-1)//step)
markers=0
for name,n in [('C',48),('D',5301)]:
    frames=rows(p/(name+'.csv'));table=rows(p/(name+'_probe.csv'));ab=rows(p/(name+'_blind.csv'))
    assert sha(p/(name+'.csv'))==meta[name]
    assert len(table)==len(ab)==n and len(frames)==2*n
    assert len({v['sha256'] for v in frames})==len(frames)
    if name=='C':
        ls=jsonl(p.parents[3]/'P30W双RGB_20261211/eval/labels.jsonl')
        labels={v['sha256']:v for v in ls}
        for f in frames:
            l=labels.pop(f['sha256'])
            assert all(int(f[k])==int(l[k] is True) for k in ['occupied','obstacle','clear'])
            assert int(f['alarm'])==int(not l['clear'])==int(bool(l['obstacle'] or l['occupied']))
        assert not labels
    for i,(r,b) in enumerate(zip(table,ab)):
        f=frames[i*2:i*2+2]
        assert [z['camera'] for z in f]==['video0','video2']
        assert r['seq']==b['seq']==str(i+int(name=='C'))
        assert all((int(z['red'])>=9)==(int(z['marker'])==1) for z in f)
        risk=any(int(z['near']) or int(z['uncertain']) for z in f)
        alarm=any(int(z['alarm']) for z in f)
        old=any(int(z['marker']) for z in f)
        assert old==int(r['marker']) and alarm==int(r['alarm']) and risk==int(r['person'])
        assert r['marker_only']==('HOLD' if old else 'ACCEPTED')
        assert r['v10_only']==('HOLD' if alarm or risk else 'ACCEPTED')
        assert b['incomplete']=='REVIEW'
        for v in f:
            assert b[v['camera']+'_alone']==('HOLD' if int(v['alarm']) else 'ACCEPTED')
            assert int(b[v['camera']+'_lost_warning'])==int(alarm and not int(v['alarm']))
        ok=False
        if name=='D':
            z=hist[i]
            assert all(v['sha256']==q['sha256'] and int(v['alarm'])==q['alarm'] for v,q in zip(f,z['views']))
            at=origin+tick(z['ready_ns'])*step
            assert int(r['check_ns'])==at and z['ready_ns']<=at<z['ready_ns']+step
            ok=(not z['invalid'] and z['strict_links'] and at+step-z['stamp_ns']+z['conversion_ns']<=250000000)
            assert ok==int(r['window_ok'])
        assert r['guarded']==r['running']==('HOLD' if ok else 'REVIEW')
        assert r['isolated']==r['positive']==('REVIEW' if not ok else 'HOLD' if alarm or risk else 'ACCEPTED')
        assert b['running_without_guard']==('RUNNING' if r['isolated']=='ACCEPTED' else r['isolated'])
    print(name,'pairs',n,'frame alarms',sum(int(z['alarm']) for z in frames),'graph probes',10*n)
sim=rows(p/'synthetic.csv')
assert len(sim)==1920 and len(set(v['pixels_sha256'] for v in sim))==ctrl['synthetic']['unique_pixels']==53
assert Counter(r['flag'] for r in sim)==ctrl['synthetic']['flags']
trajectory=rows(p/'ticks.csv');graph=rows(p/'graph.csv')
cnt=Counter(tick(v['ready_ns']) for v in hist)
alarm=Counter(tick(q[0]) for v in hist for q in v['early'])
fault=Counter(tick(int(v['at_ns'])) for v in rows(src/'faults.csv'))
assert len(trajectory)==max(cnt)+1
for i,r in enumerate(trajectory):
    assert int(r['ms'])==i*20 and r['permit']==r['admit']=='0'
    assert int(r['n'])==cnt[i] and int(r['alerts'])==alarm[i] and int(r['faults'])==fault[i]
assert len(graph)==(len(trajectory)+9)//10
assert all(r['status']=='REVIEW' and int(r['ms'])==200*i and 'STOP' in r['effect'] for i,r in enumerate(graph))
print('continuous ticks, graph, full, early, faults',len(trajectory),len(graph),sum(cnt.values()),sum(alarm.values()),sum(fault.values()))
print('isolated controls from raw labels, timing, IDs, ledger and synthetic totals agree')
