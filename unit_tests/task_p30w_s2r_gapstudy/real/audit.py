"""Independent count and first alarm checks. Only consumes numeric traces."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent


def tests():
    for path in sorted(ROOT.glob('unit_tests/*/evidence/*/run.json')):
        raw=json.loads(path.read_text())
        log=path.with_name('stderr.log').read_text()
        n=int(re.search('Ran (\\d+) test',log)[1])
        status=Counter(re.findall(r'\.\.\. (ok|FAIL|ERROR|skipped)',log))
        assert sum(status.values())==n
        yield dict(id=path.parent.name,phase=raw['phase'],passed=status['ok'],executed=n-status['skipped'],
                   errors=status['ERROR'],failures=status['FAIL'],skipped=status['skipped'],
                   pct=round(100*status['ok']/(n-status['skipped']),3))


def audit(folder):
    def read(stem):
        with (folder/(stem+'.csv')).open() as f:
            return list(csv.DictReader(f))
    def stamp(r):
        return max(int(r[k+'_ns']) for k in ('front','rear'))
    bits=defaultdict(list)
    for r in read('冲突'):
        bits[r['run'],r['first'],r['mode']].append(r)
    controls=defaultdict(Counter)
    for (run,seq,m),rows in bits.items():
        assert len(rows)==21
        for i,r in enumerate(rows):
            assert int(r['seq'])==int(seq)+i
            for side in ('front','rear'):
                if i:
                    assert 0<int(r[side+'_ns'])-int(rows[i-1][side+'_ns'])<150000000
                expected=i>=2 and all(0<=int(z['n_'+side])<=30 for z in rows[i-1:i+1])
                assert expected==bool(int(r['dct_'+side]))
        if m.startswith('live') or m=='raw':
            for region in ('all',run,r['state']):
                rec=controls[region+'_'+m]
                rec['windows']+=1
                rec['n']+=19
                for method in ('dct','old'):
                    flags=[int(z[method+'_front']) or int(z[method+'_rear']) for z in rows[2:]]
                    rec[method+'_any']+=int(any(flags))
                    rec[method+'_flags']+=sum(flags)
    results=defaultdict(list)
    for r in read('逐窗'):
        tag,m,method=r['target'],r['mode'],r['rule']
        rows=bits[r['run'],r['first'],m]
        lanes=('front','rear') if tag=='both' else (tag,)
        checks={'lag8':['old'],'dct':['dct'],'union':['dct','old']}[method]
        hits=[i for i,z in enumerate(rows)
              if all(any(int(z[k+'_'+lane]) for k in checks) for lane in lanes)]
        assert int(r['hit'])==bool(hits)
        if hits:
            assert int(r['at'])==hits[0]
            assert int(r['elapsed_ns'])==stamp(rows[hits[0]])-stamp(rows[1])
        else:
            assert not r['at'] and not r['elapsed_ns']
        r['by_tick4']=int(bool(hits) and hits[0]<=4)
        r['sustained']=int(bool(hits) and hits==list(range(hits[0],21)))
        for region in ('all','long' if r['cohort']=='long' else 'prior',r['state'],r['run']):
            results[region+'_'+m+'_'+method].append(r)
    summary={}
    for label,rows in results.items():
        elapsed=[int(x['elapsed_ns'])/1e6 for x in rows if x['hit']=='1']
        summary[label]=dict(n=len(rows),hit=len(elapsed),by_tick4=sum(x['by_tick4'] for x in rows),
                            sustained=sum(x['sustained'] for x in rows),other=sum(int(x['healthy_hit']) for x in rows),
                            ms=[round(fun(elapsed),4) for fun in (min,statistics.median,max)] if elapsed else [])
    return dict(tests=list(tests()),controls=controls,results=summary,
                verified=dict(events=len(read('逐窗')),replayed_pairs=21*len(bits)),
                untested=['independent run','natural failure labels','exposure skew','physical stop'])


if __name__=='__main__':
    print(json.dumps(audit(ROOT/'正式'),ensure_ascii=False,indent=2,sort_keys=True))
