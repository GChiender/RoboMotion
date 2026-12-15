"""Read-only, independent consistency checks of the two generated phase tables."""
from collections import defaultdict
from pathlib import Path
import csv,sys,json,hashlib,math
from s2r_impact.archive_local import b

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def check(a,other):
    assert a!=other and not sys.flags.optimize
    inputs=json.loads((a/'来源.json').read_text())
    for name,digest in inputs['code'].items():
        src=Path(__file__).resolve().parent
        if name.endswith('.py'):src=src.parents[2]/'Tools/p30w_motion/s2r_hipphase'
        assert sha(src/name)==digest,name
    assert len(inputs['files'])==len(inputs['clips'])==8
    for p in sorted(a.iterdir()):
        b.inspect_sim(p)
        if p.suffix in ('.csv','.json'):
            assert sha(p)==sha(other/p.name),p.name
            print(p.name,sha(p))
    for label,offset in [('',0),('错相',100)]:
        groups=defaultdict(dict)
        seeds=defaultdict(list)
        for v in read(a/(label+'轨迹.csv')):
            k=(v['clip'],int(v['b_ns']))
            assert v['arm'] not in groups[k]
            groups[k][v['arm']]=v
            if v['arm']=='record':seeds[k[0]].append(v)
        assert len(seeds)==8
        for c in inputs['clips']:
            vv=seeds[c['clip']]
            if offset==0:assert len(vv)==c['n']
            for i,v in enumerate(vv):
                n=c['on']+(offset+200*i)*10**6
                base=int(v['b_ns'])
                assert int(v['nominal_ms'])==offset+200*i
                assert n<=base<n+10**7 and base+120*10**6<c['off']
                assert 0<=base-int(v['j_ns'])<=4*10**6
                assert int(v['j_ns'])<=base
        for g in groups.values():
            assert len(g)==11
            assert len({r['initial'] for name,r in g.items() if name not in ('zero','advance','deep')})==1
            assert len({g[s]['tape'] for s in ('record','zero','advance','deep','mu55','mu85')})==1
        allrows=read(a/(label+'逐窗.csv'))
        assert len(allrows)==len(groups)*12*2
        assert len({(x['clip'],x['b_ns'],x['arm'],x['ms']) for x in allrows})==len(allrows)
        for x in allrows:
            assert (x['clip'],int(x['b_ns'])) in groups
            assert math.isclose(float(x['hip'])**2,sum(float(x['hip_'+ax])**2 for ax in ('FL','FR','RL','RR'))/4,abs_tol=1.e-14)
        for s in read(a/(label+'片段.csv')):
            if s['clip']!='pure':continue
            bins=defaultdict(list)
            for x in allrows:
                if (x['kind']=='lateral' and x['arm']==s['arm'] and x['ms']==s['ms']
                    and s['phase'] in ('all',x['phase'])):bins[x['clip']].append(float(x['hip'])**2)
            assert len(bins)==4 and sum(map(len,bins.values()))==int(s['n'])
            assert math.isclose(float(s['hip']),math.sqrt(sum(sum(vals)/len(vals) for vals in bins.values())/4))
        hits=read(a/(label+'方向.csv'))
        print(offset,'ms',len(groups),'starts',len(allrows),'scores',len(hits),'hypothesis pairs',
              sum(int(x['fixed']) for x in hits),'fixed',sum(int(x['flipped']) for x in hits),'flipped')

if __name__=='__main__':check(*map(Path,sys.argv[1:]))
