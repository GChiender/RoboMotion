"""Reconstruct paired timing and crossed clocks directly from preserved rows."""
import csv,json,re
from hashlib import sha256
from pathlib import Path
from statistics import median

T=Path(__file__).resolve().parent
PATH=T/'正式'
Q=20_000_000

def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def check():
    for phase,log in [('green','green7.log'),('regression','regression2.log')]:
        stage=T/'unit_tests/gpu/evidence'/Path((T/log).read_text().strip()).name
        meta=json.loads((stage/'run.json').read_text())
        assert meta['phase']==phase and meta['returncode']==0
        records=(stage/'stderr.log').read_text()
        assert 'Ran 13 tests' in records and records.endswith('OK\n')
        assert len(re.findall(r'\.\.\. ok$',records,re.M))==13
    prev=T.parents[1]/'task_p30w_s2r_linkbudget/main/诊断/阶段.csv'
    clocks={int(r['seq']):r for r in read(prev) if r['mode']=='native'}
    assert len(clocks)==5294
    rows=read(PATH/'逐对.csv')
    checks=json.loads((PATH/'证据.json').read_text())
    assert checks['source']==sha256((PATH/'逐对.csv').read_bytes()).hexdigest()
    assert len(rows)==4*584
    times=read(PATH/'时限.csv')
    assert len(times)==4
    hist={}
    for i,arm in enumerate(['splitA1','splitB1','splitB2','splitA2']):
        span=rows[i*584:(i+1)*584]
        windows=[]
        ends=-1
        hist[arm]=cost=[]
        for j,row in enumerate(span):
            seq=j+4465
            assert row['arm']==arm and int(row['seq'])==seq and int(row['warm'])==(j<8)
            line=clocks[seq]
            ns=int(row['service_ns'])
            ends=max(ends,int(line['rear'])+65_000_000)+ns
            if j<8:continue
            cost.append(ns)
            assert all(int(row[f'{k}{side}_match'])==1
                 for side in ('0','2') for k in ('full','first','ego_valid','fallback'))
            base=rows[j]
            assert all(row[k]==base[k] for k in ('terminal0','detail0','terminal2','detail2','crops'))
            if j>8:windows.append((ends,int(line['deadline'])))
        assert len(windows)==575
        stats=times[i]
        assert stats['arm']==arm and int(stats['at50ms'])==sum(t<=50_000_000 for t in cost)
        assert int(stats['worst_ns'])==min(b-a-Q for a,b in windows)
        # Enumerate phases exactly at tick changes of either endpoint.
        choices={0}|{(-a+1)%Q for a,b in windows}|{(-b)%Q for a,b in windows}
        failures=[sum((a+p+Q-1)//Q>(b+p)//Q for a,b in windows) for p in sorted(choices)]
        assert int(stats['minimum_bad'])==min(failures) and int(stats['window_ok'])==575-failures[0]
    matches=read(PATH/'配对.csv')
    assert len(matches)==2
    for row in matches:
        a,b=hist[row['ref']],hist[row['trial']]
        assert median(x-y for x,y in zip(a,b,strict=True))/1e6==float(row['gain_ms'])
    assert checks['recommend'] and all(float(r['gain_ms'])>=3 and float(r['alarm_ms'])<=0 and
            float(r['tail_ms'])<=0 and int(r['differences'])==0 for r in matches)
    print('VERIFIED 13 new, 13 regression, 2304 CPU/GPU measurements, 4608 views, 4 x 575 transitions')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require assertions')
    check()
