"""Independent timeline checks and immutable pairings for new offline missions."""
from pathlib import Path
import sys,time
from concurrent.futures import ProcessPoolExecutor
from s2r_crossing import grade as prior,ledger,metrics
from . import matrix,experiment as exp,phase,veto
from .experiment import require,load,sha,HERE,old,write

def plan(stage):
    if stage=='phase':return phase.plan()
    cases,jobs=matrix.cases() if stage=='matrix' else exp.select('pilot')
    return dict(parent=exp.PIN,cases=cases,jobs=jobs,inputs=exp.pins(),stage=stage,
                device=False,extra=matrix.stamps() if stage=='matrix' else None)

def job(root,d,rec):
    row=metrics.assess(root,d,rec)
    path=root.parent/row['source']
    log=load(path.with_name('review.json'))
    begin=release=rotate=None
    gate=veto.Observe()
    for ev in log['events']:
        t=ev['ms']
        if ev['permit'] and rotate is None:rotate=t
        if d.get('origin')=='old':
            require('initial_watch' not in ev,'baseline')
            continue
        resumed='RESUME' in ev['effects'] and ev['proof']=='relocalized'
        ok=gate.step(t,float(ev['observation'][2]),ev['stop'],ev['clear_pair'],ev['valid_pair'],resumed)
        require(ev['initial_watch']==gate.stage and gate.since==ev['initial_since']
                and ev['permit']==(ev['original'] and ok) and ev['original']<=ev['upstream'],'extra permission')
        if begin is None and gate.stage=='observe':begin=t
        if release is None and gate.stage=='released':release=t
    row.update(first_permit=rotate,watch_ms=begin,release_ms=release,entered=int(row['entry_ms'] is not None))
    if root.name=='三维':
        agent,images=ledger.receipt(root.parent,row)
    else:agent,images=None,[]
    return row,agent,images

def validate(a,stage,pool):
    root=a/{'matrix':'三维','pilot':'先导','phase':'相位/三维'}[stage]
    spec=plan(stage)
    require(spec==load(root/'设计.json'),'wrong design '+stage)
    tokens={};tasks={}
    jobs=spec['jobs']
    deadline=time.monotonic()+2000
    while len(tasks)<len(jobs) or not (root/'回执.json').exists():
        require(time.monotonic()<deadline,'expired')
        for i,j in enumerate(jobs):
            if i in tasks:
                if tasks[i].done():tasks[i].result()
                continue
            r=prior.marker(root,j)
            if r:
                tokens[i]=r;tasks[i]=pool.submit(job,root,spec['cases'][j[0]],r)
        print(stage,len(tasks),sum(r.done() for r in tasks.values()),flush=True)
        if len(tasks)<len(jobs) or not (root/'回执.json').exists():time.sleep(3)
    require(load(root/'回执.json')==[tokens[i] for i in range(len(jobs))] and spec==plan(stage),'receipt')
    results=[tasks[i].result() for i in range(len(jobs))]
    if stage=='phase':
        for r,_,items in results:
            for item in [r,*items]:item['source']='相位/'+item['source']
    return results
def check(a,out,workers):
    groups={}
    with ProcessPoolExecutor(workers) as pool:
        for stage in ('pilot','phase','matrix'):
            groups[stage]=validate(a,stage,pool)
            print(stage,len(groups[stage]),'ok',flush=True)
    oldrows=prior.read(old.HERE/'核验/任务.csv')
    key=lambda r:tuple(r[k] for k in ('batch','name','site','kind'))
    base={key(r):r for r in oldrows}
    main=[r for r,_,_ in groups['matrix']]
    for r in main:
        b=base[key(r)]
        for k in ('warning_ms','appearance_ms'):
            require(str(r[k] if r[k]!=None else '')==b[k],'different clock '+str(key(r)))
        r['baseline']=b['trace']
    out.mkdir()
    for st,name in [('pilot','先导'),('matrix','任务'),('phase','相位')]:
        prior.csv_out(out/(name+'.csv'),[r for r,_,_ in groups[st]])
    results=groups['matrix']+groups['phase']
    prior.csv_out(out/'地图.csv',prior.compare(main))
    prior.csv_out(out/'调度.csv',[agent for r,agent,items in results])
    prior.csv_out(out/'站点.csv',[pic for r,agent,items in results for pic in items])
    write(out/'核验.json',dict(runs={k:len(v) for k,v in groups.items()},device=False,
          inputs=exp.pins(),hashes={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
