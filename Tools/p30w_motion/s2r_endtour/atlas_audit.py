"""Independently verify the task ledger, pair paths, combinations and original sources."""
from collections import defaultdict,Counter
from itertools import permutations,pairwise,product
from statistics import mean
import sys,json
from .atlas import CASES,BODY,RADIUS,EPS,goals,dist,near,augment,check
from .atlas_proof import certify,same
from .atlas_sources import load,read,save,write,Path,HERE,digest
from .atlas_run import lock,TABLES

def groups(rows,keys):
    result={tuple(r[k] for k in keys):r for r in rows}
    check(len(result)==len(rows),'duplicates')
    return result

def by(rows,keys):
    out=defaultdict(list)
    for row in rows:out[tuple(row[k] for k in keys)].append(row)
    return out

def permutations_proof(scene,start,left,table,proposals,best):
    stations=goals(scene)
    check(len(table)==6,'pair count')
    edges={}
    for r in table:
        a,b,path=r['a'],r['b'],r['line']
        check(a!=b and (a,b) not in edges,'duplicate pair')
        if path:
            check(path[0]==stations[a] and path[-1]==stations[b] and
               near(scene,path)>=RADIUS-EPS,'unsafe pair')
        edges[a,b]=path
    for (a,b),path in list(edges.items()):
        reverse=path[::-1] if path else None
        check(edges.setdefault((b,a),reverse)==reverse,'direction mismatch')
    orders=list(permutations(left))
    check(len(orders)==len(proposals),'permutation count')
    valid=[]
    for order,r in zip(orders,proposals,strict=True):
        line=[edges[pair] for pair in pairwise((start,*order,0))]
        value=sum(dist(a,b) for path in line for a,b in pairwise(path)) if all(line) else None
        same(r,order='-'.join(map(str,order)),distance=value,connected=int(all(line)))
        if value is not None:valid.append((round(value,9),order,value,line))
    winners=[r for r in proposals if int(r['chosen'])]
    if not valid:
        check(not winners and (best is None or not best['order']),'spurious path')
        return None
    _,order,value,legs=min(valid)
    check(len(winners)==1 and best and tuple(best['order'])==order and abs(value-best['distance'])<EPS
          and best['legs']==legs,'not best')
    same(winners[0],order='-'.join(map(str,order)),chosen=1)
    return value

def audit(dest):
    pin=lock(dest)
    pin['tables']={name:digest(dest/(name+'.csv')) for name in TABLES}
    check(pin==json.loads((dest/'工单冻结.json').read_text()),'source and event seal')
    meta,rooms=load()
    check(rooms==json.loads((dest/'几何.json').read_text()),'original layouts')
    roster=read(dest,'场景')
    check(len(roster)==len(meta),'roster')
    for r,t in zip(roster,meta,strict=True):same(r,**t)
    designs=json.loads((dest/'预案.json').read_text())
    raw=json.loads((dest/'连通.json').read_text())
    offers=read(dest,'候选')
    tasks,ev,lines,visits=[read(dest,n) for n in TABLES]
    keys=('site','mode')
    jobs=groups(tasks,keys)
    check(set(jobs)==set(product(rooms,CASES)) and set(designs)==set(rooms),'cases')
    for rows,idx in [(ev,('n',)),(lines,('action_id','part')),(visits,('station',)),(offers,('order',))]:
        groups(rows,keys+idx)
    events,legs,proof,plans,pairs=[by(rows,keys) for rows in (ev,lines,visits,offers,raw)]
    check(set(events)==set(jobs) and not (set(legs)|set(proof))-set(jobs) and
          set(plans)==set(pairs)==set(product(rooms,('normal','detour'))),'orphan steps')
    detail=[]
    for info in meta:
        k=info['site']
        scene=rooms[k]
        design=designs[k]
        check(set(design)==set(CASES) and not design['normal']['extra'],'profiles')
        normal=design['normal']['result']
        first,*left=normal['order']
        n=(k,'normal')
        d=(k,'detour')
        short=permutations_proof(scene,0,[1,2,3],pairs[n],plans[n],normal)
        changed=augment(scene,design['detour']['extra'])
        permutations_proof(changed,first,left,pairs[d],plans[d],design['detour']['result'])
        for mode in CASES:
            pair=k,mode
            certify(jobs[pair],events[pair],legs[pair],proof[pair],scene,design)
        default=float(plans[n][0]['distance'])
        check(short<=default+EPS and abs(short-float(jobs[n]['distance']))<EPS,'regression')
        missed=jobs[d]['outcome']
        original=[scene['start'],*scene['points'],scene['start']]
        blocked=sum(near(scene,[p,q])<RADIUS-EPS for p,q in pairwise(original))
        detail.append(dict(site=k,family=info['family'],label=info['label'],shape=info['shape'],
           input_order_m=default,optimized_m=short,saved_m=default-short,strict_shorter=int(default-short>EPS),
           station_order=jobs[n]['order'],body_margin=float(jobs[n]['margin'])-BODY,
           direct_conflicts=blocked,detour=missed,detour_order=jobs[d]['order'],
           new_order=int(missed=='complete' and jobs[d]['order']!=jobs[n]['order']),
           blocked=jobs[k,'blocked']['outcome'],isolated=jobs[k,'isolated']['outcome'],
           reject=jobs[k,'reject']['outcome']))
    def summarize(label,items):
        base=sum(t['input_order_m'] for t in items)
        length=sum(t['optimized_m'] for t in items)
        return dict(family=label,sites=len(items),direct_conflicts=sum(r['direct_conflicts'] for r in items),
          shorter=sum(t['strict_shorter'] for t in items),input_order_m=base,optimized_m=length,
          saved_m=base-length,saving_pct=100*(base-length)/base,body_margin=min(r['body_margin'] for r in items),
          detour_complete=sum(t['detour']=='complete' for t in items),new_order=sum(t['new_order'] for t in items),
          blocked_home=sum(t['blocked']=='returned' for t in items))
    families=[summarize(f,items) for (f,),items in sorted(by(detail,('family',)).items())]
    overview=[]
    for mode in CASES:
        case=[r for r in tasks if r['mode']==mode]
        count=Counter(r['outcome'] for r in case)
        complete={r['site'] for r in case if r['outcome']=='complete'}
        overview.append(dict(mode=mode,maps=len(case),
             **{k:count[k] for k in ('complete','returned','stopped','refused')},
             completed_families=len({t['family'] for t in detail if t['site'] in complete}),
             visits=sum(int(r['visits']) for r in case),pending=sum(3-int(r['visits']) for r in case),
             events=sum(int(r['events']) for r in case),moves=sum(int(r['grants'])-int(r['visits']) for r in case),
             distance=sum(float(r['distance']) for r in case)))
    total=summarize('All',detail)
    total.update(families=len(families),originals=len({r['source'] for r in meta}),
        cohorts=len({r['cohort'] for r in meta}),tasks=len(tasks),profiles=overview,
        statuses=dict(sorted(Counter(r['status'] for r in ev).items())),
        events=len(ev),visits=len(visits),edges=len(lines),completed=sum(s['complete'] for s in overview),
        pending=sum(s['pending'] for s in overview),cases=len(CASES),body_radius=BODY,radius=RADIUS,
        min_distance=min(float(r['margin']) for r in lines),alternative_orders=len(offers),
        relaunches=sum(r['phase']=='1' and r['status']=='QUEUED' for r in ev),
        geometric_only=True,new_layouts=0,local_engine=True,cloud=False,training=False,physics=False,
        hardware=False,new_sensors=False,independent=False)
    check(len(families)==123 and total['pending']+len(visits)==3*len(tasks)
       and total['statuses']['ACCEPTED']==total['statuses']['STEP_DONE']+total['statuses']['COMPLETED'],
       'totals')
    save(dest,'逐图',detail)
    save(dest,'逐类',families)
    save(dest,'分组',overview)
    write(dest/'判定.json',total)
    return total

def score(dest):
    from .atlas_report import report
    report(dest,audit(dest))

if __name__=='__main__':score(Path(sys.argv[1]))
