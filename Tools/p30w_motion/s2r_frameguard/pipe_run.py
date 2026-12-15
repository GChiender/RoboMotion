"""Compare archive clocks, keeping old acceptance behavior and no hardware access."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from pathlib import Path
from s2r_recovery.budget_replay import load,D,ROOT,read,HASH
from s2r_newaisle.texture_run import digest,write,require
from .pipe import MS, STEP, TTL
from .pipe_clock import envelope,trace,pairs,forks
from .pipe_events import replay,compare


def collect(session):
    rows,frames,faults,terminal=load(session)
    gpu=read((D if session=='D' else ROOT/'replay')/'gpu.jsonl')
    spec={'时限反例':[],'流水线':[],'板端':[],'分路':[],'提示':compare(session,rows,gpu)}
    for name,raw,unpaired in pairs(session):
        spec['板端'].extend(envelope(name,raw,unpaired,spec['时限反例']))
        spec['分路'].extend(forks(name,raw))
        if name=='D1':
            spec['板端'].extend(envelope('D7+',raw[7:],0,spec['时限反例']))
            spec['分路'].extend(forks('D7+',raw[7:]))
        if name.endswith('1'):
            spec['流水线'].extend(trace(session,raw,rows,frames,gpu))
    spec['锁止']=replay(session,rows,gpu,faults)
    return spec


def checked():
    require((TTL, STEP)==(250*MS,20*MS),'deadline')
    require(all(digest(path)==expected for path,expected in HASH.items()),'archive changed')
    with ProcessPoolExecutor(max_workers=2) as pool:
        d,c=pool.map(collect,('D','C'))
    result={k:d[k]+c[k] for k in d}
    sizes={'时限反例':8,'流水线':16,'板端':84,'分路':8,'提示':24,'锁止':40}
    require({k:len(v) for k,v in result.items()}==sizes,'coverage')
    return result


def summary(data):
    sessions={}
    for s in 'DC':
        def select(table):return [r for r in data[table] if r['session']==s]
        alerts=[x for x in select('提示') if x['subset']=='all' and x['emit_us']==0]
        modes={r['mode']:r for r in select('流水线')}
        locks=select('锁止')
        measures=['ticks','published','old_clear','candidate_clear','extra_alarm_ticks',
            'extra_people_ticks','invalid_ticks','earlier_before_latch','added_notes']
        sessions[s]=dict(modes=modes,alerts=alerts,
              gate={k:sum(r[k] for r in locks) for k in measures})
    return dict(session=sessions,frames={'D':5301,'C':6400},
        phases=20,ttl_ms=250,step_ms=20,new_device_runs=0,hardware_verified=False,
        model_updated=False,physics_rerun=False,independent_trials=False,
        archive_sha256=sorted(HASH.values()),branch_limits=data['分路'],
        witnesses=data['时限反例'],coverage={k:len(v) for k,v in data.items()})


def execute(dest):
    data=checked()
    result=summary(data)
    from .pipe_report import describe
    report=describe(result,data)
    dest.mkdir(parents=True,exist_ok=False)
    for k,rows in data.items():
        write(dest/(k+'.csv'),rows)
    (dest/'汇总.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    (dest/'报告.md').write_text(report)
    print('PASS pipe',result['coverage'])


if __name__=='__main__':execute(Path(sys.argv[1]))
