"""Simulation-only review with immutable archived baseline and two perturbations."""
import csv,json,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_wheelhold.dispatch import queue
from .context import HERE
from .patrol import inspect,require,sha

def read(name):
    with (HERE/'巡检'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def task(root,site,strict):
    from .context import REGISTER
    for label,pin in REGISTER.items():require(sha(HERE/'巡检'/label)==pin,'changed evidence')
    row,stations=inspect(root,site,strict)
    order,=[r for r in read('工单.csv') if r['site']==site]
    targets=[r for r in read('到站.csv') if r['site']==site]
    def encode(r):return {key:'' if value is None else str(value) for key,value in r.items()}
    require(encode(row)==order and list(map(encode,stations))==targets,'different trial')
    return dict(site=site,device=False,qualified=row['approved'],rejected=row['rejected'],
        proposal=row['proposal'],panels=row['panels'],approved=row['approvals'],completed=row['complete'],
        unknown=row['unknown'],restarts=row['restarts'],candidate_qualified=row['qualified'],joint_review=row['approved'],
        home_mm=row['home_mm'],trace=row['trace'],rgb=row['rgb'],baseline=row['base_trace'],stress=row['pressure_trace'])

def dispatch(mode,sites):
    require(mode in ('dispatch','replay-queue'),'invalid mode')
    def trial(site):
        if mode=='replay-queue':return task(HERE/'试验',site,False)
        with TemporaryDirectory(prefix='candidate-') as scratch:
            subprocess.run([sys.executable,'-Bu','-m','s2r_impulse.routes',scratch,site],check=True,stdout=sys.stderr)
            return task(Path(scratch),site,False)
    return dict(queue(sites,trial),proposal_source='offline_script',service=False,baseline='archived',
           stress='archived',candidate='rerun' if mode=='dispatch' else 'archived',delays_ms=[0,4,5.5])

if __name__=='__main__':
    mode,*sites=sys.argv[1:]
    doc=dispatch(mode,sites)
    print(json.dumps(doc,ensure_ascii=False,indent=2))
    sys.exit(0 if doc['state']=='COMPLETED' else 3)
