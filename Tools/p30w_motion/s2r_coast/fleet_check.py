"""Audit all 320 flat layouts. Compare mission designs on shared S/T maps, never pool outcomes."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import sys,json
from s2r_refuge.fleet_check import check_one,read,write
from .fleet import design,ledger,sha,require,pins,save,HERE,DATA,route

def length(scene,legs):
    p=[scene['start']]+[q for leg in legs for q in leg]
    return sum(map(dist,p,p[1:]))

def pair(records,maps):
    flat={r['site']:r for r in records if r['case']=='nominal'}
    sets=[
        (DATA/'视觉/起点与转向01','宽带','宽带核验/任务.csv',
         '5faccfd50f9710e9a9fecd2fa67e08f1e59894eac377d76e8e870884955ce170',
         'a73fd4aa399c856396e12aa530e062258b8b40a4c25c4da0c496b80cd2ad5fd2'),
        (HERE/'main/新图','straight','../核验/straight/任务.csv',
         'b177ff9fc1ffd94f351648f8c431c7632fd5e25eb91193b9a90a5ea56623dbbc',
         'a810c70543016993dce3b8cc890865b864008b054772561af3077531526792cd')]
    for base,branch,report,pin,receipt in sets:
        plan=base/branch/'设计.json'
        table=base/report
        require(sha(plan)==pin and sha(table)==receipt,'comparison source')
        d=json.loads(plan.read_text())
        refs=[x for x in read(table) if x['kind']=='avoid_clear']
        require(len(refs)==len(d['maps'])==len({r['site'] for r in refs})==32,'comparison scope')
        for r in refs:
            site=r['site']
            v=flat[site]
            scene=maps[site]
            require(d['maps'][site]==scene and sha(base/r['source'])==r['trace'] and r['target']=='0','pair')
            legs=route.itinerary(scene)
            b=d['closures'][site]
            require(b['reservation']==[3.,2.,6.2,9.2,1.0],'lane')
            yield dict(site=site,branch=branch,same_route=int(legs==b['legs']),flat_m=length(scene,legs),
                reserved_m=length(scene,b['legs']),flat_ok=int(v['verified'] and v['reported_passed']),
                reserved_ok=int(r['usable']),reserved_reason=r['reason'],flat_sha=v.get('raw_sha256'),reserved_sha=r['trace'])
def audit(root,out):
    maps,rows=design()
    require(read(root/'选图.csv')==rows and json.loads((root/'设计.json').read_text())==dict(
        maps=maps,inputs=pins(),cases=list(ledger.CASES),device=False,model='SE2',authorized=False),'unexpected plan')
    results=json.loads((root/'回执.json').read_text())
    jobs=[(root,scene,case) for scene in maps.values() for case in ledger.CASES]
    require(len(results)==len(jobs)==640,'incomplete')
    with ProcessPoolExecutor(12) as pool:
        records=list(pool.map(check_one,[(*j,r) for j,r in zip(jobs,results,strict=True)]))
    comparisons=list(pair(records,maps))
    good=[r for r in records if r['verified'] and r['reported_passed']]
    report=dict(jobs=len(records),verified=len(good),failed=[r['site']+'-'+r['case'] for r in records if r not in good],
       by_case=dict(Counter(r['case'] for r in good)),families=len({r['family'] for r in records}),
       totals={k:sum(r[k] for r in good) for k in ('events','samples','db_events','receipts','panels','alarms')},
       pairs=len(comparisons),same_route=sum(r['same_route'] for r in comparisons),reserved_failures=[r['site'] for r in comparisons if not r['reserved_ok']],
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
