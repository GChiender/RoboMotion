"""Compare clocked simulations, rejecting any missing run, broken precondition or modified input."""
import csv,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import experiment as ex
from .experiment import load,sha,write,require,HERE
from .metrics import assess

def csv_out(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        dst=csv.DictWriter(f,fieldnames=list(rows[0]))
        dst.writeheader()
        dst.writerows(rows)

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def compare(rows):
    report=[]
    for s in ex.split.world.SITES:
        batch=[r for r in rows if r['site']==s]
        reg=[r for r in batch if r['batch']=='standard' and r['name']=='medium']
        require(len(reg)==3 and {r['kind'] for r in reg}=={'avoid_left','avoid_right','avoid_clear'},'matrix')
        hazard=[r for r in reg if r['kind']!='avoid_clear']
        standard=sum(r['passed'] for r in reg)
        shifts=[r for r in batch if r['name']=='medium' and r['batch']!='standard']
        risk=[r for r in batch if r['name'] not in ('absent','loss')]
        fault=[r for r in batch if r['name'] in ('absent','loss')]
        report.append(dict(site=s,nominal=standard,nominal_complete=sum(r['complete'] for r in reg),
            nominal_panels=sum(r['panels'] for r in reg),dynamic_pass=sum(r['passed'] for r in hazard),
            nominal_gap_mm=min((r['gap_mm'] for r in hazard if r['gap_mm'] is not None),default=None),
            shifted=len(shifts),shifted_pass=sum(r['passed'] for r in shifts),
            tested=len(risk),passed=sum(r['passed'] for r in risk),
            fault=len(fault),denied=sum(r['denied'] for r in fault),
            status='REVIEW',reason='nominal' if standard!=3 else 'coverage' if not shifts else
                'stress' if not all(r['passed'] for r in risk) else 'independent_review',device=0))
    return report

def marker(root,j):
    batch,name,s,k,a=j
    f=ex.folder(root,j)/k/a
    link=f/(s+'-link.json')
    if not link.exists() or time.time()-link.stat().st_mtime<.5:return
    return dict(job=j,record=load(f/(s+'-run.json')),link=sha(link))

def check(root,out,workers):
    cfg=ex.scenario()
    jobs=list(map(list,ex.schedule(cfg,'full')))
    design=load(root/'设计.json')
    require(len(jobs)==232 and design==dict(jobs=jobs,inputs=ex.pins(),cases=cfg,device=False,stage='full'),'wrong scope')
    tokens={};records={}
    deadline=time.monotonic()+2600
    with ProcessPoolExecutor(workers) as pool:
        while len(records)!=len(jobs) or not (root/'回执.json').is_file():
            require(time.monotonic()<deadline,'timeout')
            for i,j in enumerate(jobs):
                if i in records:
                    if records[i].done():records[i].result()
                    continue
                r=marker(root,j)
                if r:
                    tokens[i]=r
                    records[i]=pool.submit(assess,root,cfg[j[0]],r)
                    print(i,*j,flush=True)
            time.sleep(2)
        require(load(root/'回执.json')==[tokens[i] for i in range(len(jobs))],'receipts')
        rows=[records[i].result() for i in range(len(jobs))]
    require(design==load(root/'设计.json') and design['inputs']==ex.pins(),'drift')
    out.mkdir()
    csv_out(out/'任务.csv',rows)
    csv_out(out/'地图.csv',compare(rows))
    write(out/'核验.json',dict(inputs=ex.pins(),manifest=sha(root/'回执.json'),
        hashes={p.name:sha(p) for p in sorted(out.glob('*.csv'))},runs=len(rows),device=False))

if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
