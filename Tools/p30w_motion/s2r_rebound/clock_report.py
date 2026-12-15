"""Replay archived votes and recompute a versioned local-network experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_mapshift.epoch_report import dump
from s2r_mapshift.source import read,sha,require,put,HERE as SRC
from .clock_sweep import grid,scan,blind,METHODS
from .clock_panel import matrix,FAULTS
from .clock_retry import trial_table
BASE=Path(__file__).resolve().parents[3]
HOME=BASE/'unit_tests/task_p30w_s2r_rebound/clock'
OUT=HOME/'正式'
PIN='a8e0a48c58de875e0810fa21edb02cf106000a587f550dd11e774fc0f00c0b75'
PRIOR=SRC.parent/'epoch/正式'


def binding():
    manifest=SRC.parent/'SHA256SUMS'
    require(sha(manifest)==PIN,'parent')
    files=[*Path(__file__).parent.glob('clock*.py'), HOME/'plan.md']
    old={name:digest for digest,name in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    inputs=[PRIOR/'五类物理工单.csv',PRIOR/'时差枚举.csv',
            *Path(__file__).parent.with_name('s2r_mapshift').glob('epoch*.py')]
    for path in inputs:
        require(old[str(path.relative_to(BASE))]==sha(path),'prior changed')
    return dict(parent=PIN,files={str(f.relative_to(BASE)):sha(f) for f in sorted(files+inputs)})


def produce(out):
    inputs=binding()
    with ProcessPoolExecutor(5) as pool:
        measurements=[r for group in pool.map(scan,grid()) for r in group]
    compare=[{k:str(v) for k,v in r.items()} for r in measurements if r['method']!='owner']
    require(compare==[r for r in read(PRIOR/'时差枚举.csv') if r['method'] in METHODS],'prior sweeps')
    dump(out/'延迟组合.csv',measurements)
    totals=[]
    for init in (0,1):
        for pattern in ('unchanged','flip','brief'):
            for method in METHODS:
                part=[r for r in measurements if (r['initial'],r['pattern'],r['method'])==(init,pattern,method)]
                totals.append(dict(initial=init,pattern=pattern,method=method,
                    **{k:sum(r[k] for r in part) for k in ('total','go','replan','hold','blocked_go','stale','unnecessary')}))
    dump(out/'延迟汇总.csv',totals)
    count=sum(r['total'] for r in totals if r['method']=='owner')
    require(count==903904,'missing combinations')
    dump(out/'失效边界.csv',[r for d in range(101) for r in blind(d)])
    print('timing grid',count,'method count',len(METHODS),flush=True)
    attempts,retries=trial_table()
    dump(out/'重试.csv',attempts)
    dump(out/'重试汇总.csv',retries)
    jobs,faults,stats=matrix()
    dump(out/'异步复核.csv',jobs)
    dump(out/'工单统计.csv',stats)
    dump(out/'交接干预.csv',faults)
    groups=[]
    for kind in FAULTS:
        r=[r for r in faults if r['condition']==kind]
        groups.append(dict(condition=kind,jobs=len(r),trials=sum(x['trials'] for x in r),
                           passed=sum(x['passed'] for x in r)))
    dump(out/'交接统计.csv',groups)
    require(inputs==binding(),'concurrent edit')
    put(out/'来源.json',dict(offline=True,hardware=False,**inputs,delay_cases=count,
            jobs=150,original_frames=1530,original_rounds=510,original_grants=118,
            interventions=sum(x['trials'] for x in groups[1:]),
            retry_cases=len(retries),retry_attempts=len(attempts)))
    print('archived jobs 150, reviews 510, grants 118, interventions',sum(x['trials'] for x in groups[1:]),flush=True)


def run(verify):
    with TemporaryDirectory() as scratch:
        out=Path(scratch)
        produce(out)
        names=sorted(p.name for p in out.iterdir())
        from s2r_impact.archive_local import b
        for name in names:b.inspect_sim(out/name)
        if verify:
            require(sorted(p.name for p in OUT.iterdir() if p.suffix in ('.json','.csv'))==names,'file list')
            for name in names:require(sha(OUT/name)==sha(out/name),'mismatch '+name)
        else:
            OUT.mkdir()
            for name in names:
                with (OUT/name).open('xb') as f:f.write((out/name).read_bytes())
                require(sha(OUT/name)==sha(out/name),'copy')
        print(len(names),'verified' if verify else 'published')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
