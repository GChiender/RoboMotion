"""Offline Agent queries and bounded single diagnostic experiments. No robot transport."""
import sys,json,math,tempfile
from pathlib import Path
from . import report,held,batch,check
from .world import SITES,FULL
from .trial import HERE,OLD,sha,load,read,require
from s2r_sweep.layout import HOME
PIN='d0af09bff7a06f175f47fd020d90544d32f324e62f16821b5fc2ddc4d27eaa4f'

def evidence(site):
    root=OLD.parent/'停车响应01'
    manifest=root/'SHA256SUMS'
    require(root.resolve()==root and sha(manifest)==PIN,'version')
    pins={n:h for h,n in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    def verify(name):
        f=root/name
        require(f.resolve()==f and f.is_relative_to(root) and sha(f)==pins[name],'corrupt '+name)
        return f
    def rows(name):return [r for r in read(verify('汇总/'+name+'.csv')) if r['site']==site]
    ref,=rows('调度')
    cases=[r for r in rows('总表') if r['strategy']=='long']
    state=report.gate(site,cases)
    require(ref['decision']==state and len(cases)==int(ref['tests']) and ref['device']=='0' and
        sum(int(r['chosen']) for r in cases)==int(ref['passed']),'invalid summary')
    for r in cases:
        verify(r['source'])
        require(pins[r['source']]==r['trace'],'trace')
    return ref,cases

def request(site,pose):
    def status(reason,n=0,k=0):
        return dict(site=site,device=False,simulation_only=True,started=False,reason=reason,cases=n,passed=k,
            result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW')
    if site not in SITES:return status('UNKNOWN')
    if len(pose)!=3 or not all(type(p) in (float,int) and math.isfinite(p) for p in pose):return status('INVALID_POSE')
    if math.dist(pose[:2],HOME)>.08:return status('HOME_POSITION')
    if abs(math.remainder(pose[2],360))>5:return status('HOME_HEADING')
    try:
        r,cases=evidence(site)
        return status(r['decision'],len(cases),int(r['passed']))
    except (AssertionError,RuntimeError,ValueError,KeyError,TypeError,OSError):return status('EVIDENCE')

def run(site,case='clear'):
    cfg,tasks,extra=held.freeze()
    kind='avoid_'+case
    tasks=[t for t in tasks if t[0]==site and t[2] in (kind,'avoid_clear')]
    require((site,'long',kind) in tasks,'unregistered')
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/'留图'
        batch.launch(root,cfg,tasks,len(tasks),extra)
        check.collect(root,Path(d)/'核验',len(tasks),cfg,tasks,dict(sources=batch.sources(),extra=extra),'holdout','blend')
        live=read(Path(d)/'核验/任务.csv')
        for r in live:
            original=HERE/r['source']
            require(sha(original)==r['trace'] and load(original.with_name('review.json'))==load((Path(d)/r['source']).with_name('review.json')),'replay')
            if (HERE/'留图核验/任务.csv').exists():
                rows=read(HERE/'留图核验/任务.csv')
                require(r in rows,'review')
        row,=[a for a in live if a['strategy']=='long' and a['kind']==kind]
        return dict(site=site,case=case,simulation_only=True,device=False,reruns=len(live),signed=int(row['signed']),
            mission_result=row['reason'],passed=bool(int(row['chosen'])),overlap_ms=float(row['overlap_ms']),
            trace=row['trace'],evidence=str(HERE/row['source']))

if __name__=='__main__':
    cmd=sys.argv[1];site=sys.argv[2] if len(sys.argv)>2 else ''
    if cmd=='one':
        v=run(site,*sys.argv[3:])
        ok=v['passed']
    elif cmd=='dispatch':
        try:pose=list(map(float,sys.argv[3:]))
        except ValueError:pose=[]
        v=request(site,pose)
        ok=v['result']=='OFFLINE_ONLY'
    else:raise ValueError('invalid option')
    print(json.dumps(v,ensure_ascii=False))
    sys.exit(0 if ok else 3)
