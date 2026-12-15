"""Replay station log inputs or enumerate independent timing scenarios."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from .epoch_replay import retries, archived, PARENT
from .epoch_sweep import analyze, grid, scan, METHODS
from .epoch_physical import CHANGES,review_one
from s2r_obstruction.source import put,sha,require

ROOT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_mapshift'
HOME=ROOT/'epoch'
SIM=ROOT/'main'
OFFICIAL=HOME/'正式'


def dump(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def version():
    files=[*Path(__file__).parent.glob('epoch*.py'),HOME/'plan.md',HOME/'sweep.md',
           SIM/'冻结.json']
    return {p.name:sha(p) for p in sorted(files)}


def evaluate(path):
    rows=list(retries())
    dump(path/'重试时序.csv',rows)
    replays=list(archived())
    dump(path/'封存帧对照.csv',replays)
    witnesses=[analyze(initial,changes,lag) for initial in (False,True)
               for changes in [(),(300,),(400,),(400,500),(500,),(501,),(501,502),
                               (599,),(599,600),(600,),(601,)] for lag in (0,1,2,50,99,100,101)]
    dump(path/'反例.csv',witnesses)
    with ProcessPoolExecutor(4) as pool:
        groups=[r for rows in pool.map(scan,grid()) for r in rows]
    dump(path/'时差枚举.csv',groups)
    totals=[]
    for init in (0,1):
        for pattern in ('unchanged','flip','brief'):
            for method in METHODS:
                part=[r for r in groups if (r['initial'],r['pattern'],r['method'])==(init,pattern,method)]
                totals.append(dict(initial=init,pattern=pattern,method=method,
                    **{k:sum(r[k] for r in part) for k in ('total','go','replan','hold','blocked_go','stale','unnecessary')}))
    count=sum(r['total'] for r in totals if r['method']=='review')
    require(count==903904 and len(groups)==2488,'enumeration coverage')
    dump(path/'时差统计.csv',totals)
    put(path/'枚举校验.json',dict(cases=count,methods=METHODS,groups=len(groups),replay_rows=len(replays),
        retry_steps=len(rows),objects=30,source_frames=90,prior_pin=PARENT,source=version()))
    print('clock',count,'groups',len(groups),'prior station comparisons',len(replays),flush=True)


def review(path):
    contract=json.loads((SIM/'冻结.json').read_text())
    require(contract['parent']==PARENT and contract['offline'] and all(sha(Path(p))==h
        for p,h in contract['files'].items()),'binding')
    jobs=[(s,m) for s,m in contract['jobs'] if m in CHANGES]
    require(len(jobs)==len(set(jobs))==150,'matrix')
    with ProcessPoolExecutor(4) as pool:
        result=list(pool.map(review_one,[SIM/'实跑'/(s+'_'+m) for s,m in jobs]))
    units=[u for u,_ in result]
    observations=[x for _,rows in result for x in rows]
    require(sum(unit['review_count'] for unit in units)==len(observations),'review coverage')
    dump(path/'五类物理工单.csv',units)
    dump(path/'读牌复核.csv',observations)
    metrics=[]
    for mode in CHANGES:
        cases=[u for u in units if u['mode']==mode]
        score=[x for x in observations if x['mode']==mode]
        first=[x for x in score if x['idx']==0]
        metrics.append(dict(mode=mode,jobs=len(cases),available=sum(c['corroborated'] for c in cases),
            frames=3*len(score),reviews=len(score),prior_initial_stale=sum(x['prior_unsafe'] for x in first),
            holds=sum(x['decision']=='hold' for x in first),next_grants=sum(c['next_grant']>=0 for c in cases),
            held_ticks=sum(c['held_ticks'] for c in cases),new_orders=sum(c['restart']>=0 for c in cases)))
    dump(path/'五类汇总.csv',metrics)
    put(path/'物理核对.json',dict(jobs=len(units),available=sum(m['available'] for m in metrics),
       frames=3*len(observations),reviews=len(observations),prior_first_stale=sum(x['prior_initial_stale'] for x in metrics),
       ticks=sum(x['held_ticks'] for x in units),changed_orders=sum(x['new_orders'] for x in metrics),
       contract=sha(SIM/'冻结.json'),source=version()))
    print('panel',len(units),'reviews',len(observations),'frames',3*len(observations),flush=True)


def publish(scope,verify):
    with TemporaryDirectory() as scratch:
        out=Path(scratch)
        if scope in ('clock','all'):evaluate(out)
        if scope in ('panel','all'):review(out)
        from s2r_impact.archive_local import b
        names=sorted(p.name for p in out.iterdir())
        for name in names:
            b.inspect_sim(out/name)
        if verify:
            if scope=='all':
                require(sorted(p.name for p in OFFICIAL.iterdir() if p.suffix in ('.json','.csv'))==names,'file set')
            for name in names:
                require(sha(OFFICIAL/name)==sha(out/name),'changed '+name)
        else:
            OFFICIAL.mkdir(exist_ok=True)
            require(not any((OFFICIAL/name).exists() for name in names),'use --verify')
            for name in names:
                with (OFFICIAL/name).open('xb') as f:f.write((out/name).read_bytes())
                require(sha(OFFICIAL/name)==sha(out/name),'copy')
        print(len(names),'verified' if verify else 'published')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scope',choices=['clock','panel','all'],default='all')
    p.add_argument('--verify',action='store_true')
    x=p.parse_args()
    publish(x.scope,x.verify)
