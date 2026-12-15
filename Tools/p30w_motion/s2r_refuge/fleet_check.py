"""Audit original lane-free runs and pair the exact 32 base maps with MuJoCo."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys,csv,json,gzip,hashlib
from .fleet import design,ledger,sha,require,pins,save,HERE

def read(path):
    with path.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))

def write(path,records):
    with path.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)

def check_one(args):
    root,scene,case,receipt=args
    site=scene['id']
    path=root/site/f'{site}-{case}.json.gz'
    row=dict(site=site,family=scene['family'],case=case,verified=False,error='',trace_sha256='',
             reported_passed=receipt['passed'],status=receipt['status'],reason=receipt['reason'])
    try:
        require(not path.is_symlink(),'unexpected link')
        row['trace_sha256']=sha(path)
        raw=gzip.decompress(path.read_bytes())
        record=json.loads(raw)
        require(record['result']==receipt,'different batch receipt')
        row.update(ledger.verify(scene,case,root,record))
        row['raw_sha256']=hashlib.sha256(raw).hexdigest()
    except Exception as exc:
        row.update(verified=False,error=f'{type(exc).__name__} {exc}')
    return row

def pair(records,maps):
    root=HERE/'main'
    q=root/'核验/任务.csv'
    p=root/'巡检/设计.json'
    require(sha(q)=='7f11ae7f22797c0f592b8b29883e8c372fea757c3a666f94a7bb0039e6765d4a' and
            sha(p)=='801990b59f54871275d7cb340eddd89cec2ca4a63cb4b656c6090e8ba55a9aea','comparison input')
    models=json.loads(p.read_text())['maps']
    reference=[r for r in read(q) if r['layout']=='new' and r['kind']=='direct_clear']
    flat={r['site']:r for r in records if r['case']=='nominal'}
    require(len(reference)==len(models)==len(set(r['site'] for r in reference))==32,'32 layouts')
    for r in reference:
        site=r['site']
        v=flat[site]
        require(models[site]==maps[site] and sha(root/r['source'])==r['trace'] and r['target']=='0','physical pairing')
        ok=v['verified'] and v['reported_passed']
        yield dict(site=site,flat_ok=int(ok),mujoco_ok=int(r['usable']),optimistic=int(ok and r['usable']=='0'),
                flat_reason=v['reason'],mujoco_reason=r['reason'],flat_signed=v.get('panels'),mujoco_signed=r['signed'],
                flat_home_m=v.get('home_error_m'),mujoco_home_mm=r['home_mm'],flat=v.get('raw_sha256'),mujoco=r['trace'])

def audit(root,out):
    maps,rows=design()
    require(read(root/'选图.csv')==rows and json.loads((root/'设计.json').read_text())==dict(
        maps=maps,inputs=pins(),cases=list(ledger.CASES),device=False,model='SE2',authorized=False),'unexpected plan')
    results=json.loads((root/'回执.json').read_text())
    jobs=[(root,scene,case) for scene in maps.values() for case in ledger.CASES]
    require(len(results)==len(jobs)==512,'incomplete')
    with ProcessPoolExecutor(12) as pool:
        records=list(pool.map(check_one,[(*j,r) for j,r in zip(jobs,results,strict=True)]))
    comparisons=list(pair(records,maps))
    good=[r for r in records if r['verified'] and r['reported_passed']]
    report=dict(jobs=len(records),verified=len(good),failed=[r['site']+'-'+r['case'] for r in records if r not in good],
       by_case=dict(Counter(r['case'] for r in good)),families=len({r['family'] for r in records}),
       totals={k:sum(r[k] for r in good) for k in ('events','samples','db_events','receipts','panels','alarms')},
       pairs=len(comparisons),optimistic=[r['site'] for r in comparisons if r['optimistic']],
       device=False,scope='offline SE2, no marked lane constraints, not for deployment')
    for key in ('home_error_m','min_clearance_m','stop_ms','stop_dist_m'):
        values=[r[key] for r in good if r[key] is not None]
        report[key]=[min(values),max(values)] if values else None
    out.mkdir()
    write(out/'明细.csv',records)
    write(out/'对比.csv',comparisons)
    save(out/'汇总.json',report)
    print(report)
    return report

if __name__=='__main__':
    result=audit(*map(Path,sys.argv[1:]))
    sys.exit(int(bool(result['failed'])))
