"""Audit grouped counts and timing from CSV, independent of the image processing code."""
import csv
import json
import sys
import statistics
import re
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).parent


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def checks():
    first=root/'正式'
    old=rows(first/'内容索引.csv')
    c1={int(x['seq']) for x in old if x['run']=='C1'}
    frames=rows(root/'长周期/逐帧.csv')
    assert len(old)==11745 and len(frames)==4000
    assert c1.isdisjoint(int(x['seq']) for x in frames)
    six=rows(first/'分组.csv')
    assert Counter(r['cohort'] for r in six)=={'dev':50,'prior_turn':8,'review':16}
    used=set()
    for r in six:
        assert r['continuous']=='1'
        ids={(r['run'],n) for n in range(int(r['first']),int(r['last'])+1)}
        assert len(ids)==21 and not (used&ids)
        used.update(ids)
    new=rows(root/'长周期/逐窗.csv')
    ids={(int(r['first_seq']),int(r['last_seq'])) for r in new}
    assert len(ids)==64
    for a,b in ids:
        segment={('C1',i) for i in range(a,b+1)}
        assert len(segment)==21 and used.isdisjoint(segment)
        used.update(segment)
    assert len(new)==64*4*3*2
    totals=defaultdict(list)
    for r in new:
        seq=[int(x) for x in r['qualities'].split('|')]
        assert len(seq)==20
        history=[-1]
        at=None
        for i,quality in enumerate(seq,1):
            history.append(quality)
            if len(history)>=6 and any(all(history[j]==history[j-k] for j in range(-6+k,0)) for k in (1,2,3)):
                at=i
                break
            if r['max_lag']=='8' and any(len(history)>=k+3 and history[-3:]==history[-k-3:-k] for k in range(4,9)):
                at=i
                break
        assert (str(at) if at else '') == r['at']
        if at:
            assert int(r['hit_time_ns'])-int(r['src_time_ns'])==int(r['elapsed_ns'])
        totals[r['mode'],r['max_lag']].append(r)
    report={}
    for (mode,cap),group in totals.items():
        assert len({(r['first_seq'],r['target']) for r in group})==192
        t=[int(r['elapsed_ns']) for r in group if r['hit']=='1']
        report[mode+'_'+cap]=dict(n=len(group),hit=len(t),other=sum(int(r['clean_side_hit']) for r in group),
                                   ms=[round(f(t)/1e6,4) for f in [min,statistics.median,max]] if t else [])
    controls=rows(root/'长周期/未冻结.csv')
    for label in ('untouched','liveQ7'):
        for width in (6,11):
            subset=[r for r in controls if r['input']==label and r['max_lag']=='8' and int(r['min_samples'])==width]
            report[label+'_'+str(width)]={k:sum(int(r[k]) for r in subset) for k in ('eligible','either')}
    report['state']=dict(Counter(x['state'] for x in frames))
    return report


def tests():
    for path in sorted(root.glob('unit_tests/*/evidence/*/run.json')):
        raw=json.loads(path.read_text())
        log=path.with_name('stderr.log').read_text()
        n=int(re.search('Ran (\\d+) test',log)[1])
        status=Counter(re.findall(r'\.\.\. (ok|FAIL|ERROR|skipped)',log))
        assert sum(status.values())==n
        yield dict(id=path.parent.name, phase=raw['phase'], passed=status['ok'],executed=n-status['skipped'],
                   errors=status['ERROR'],failures=status['FAIL'],skipped=status['skipped'],
                   rate=round(100*status['ok']/(n-status['skipped']),3))


if __name__=='__main__':
    result=dict(tests=list(tests()),long=checks(),untested=['independent run','physical fault','deployment'])
    print(json.dumps(result,ensure_ascii=False,indent=2))
