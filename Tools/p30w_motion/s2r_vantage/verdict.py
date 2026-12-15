"""Per-layout, paired comparisons and a fail-closed offline review decision."""
from pathlib import Path
from statistics import median
import sys
from .audit import save,load,read,require,OLD,CONFIG,sha
from .study import run,ex


def category(k):
    if k=='avoid_clear':return 'clear'
    if k in ('avoid_plus','avoid_minus'):return 'flank'
    return 'early' if k.startswith('around_') else 'sudden'


def reasons(r):
    if not r:return ['no route']
    notes=[]
    if not int(r['strict']):notes.append(r['reason'] if r['reason']!='complete' else 'return')
    if not int(r['world_valid']):notes.append('floor')
    for k in ('truncated','intersect','overlap_ms','high_ms','missed','masked_permit_after260_ms'):
        if float(r[k]):notes.append(k)
    for k in ('all_still','met_band','stop_valid'):
        if not int(r[k]):notes.append(k)
    if r['holds']!=r['restarts']:notes.append('resume')
    require(bool(notes)==(not int(r['passed'])),'unclassified '+r['trace'])
    return notes


def release(rows):
    if len(rows)!=9 or len({r['site'] for r in rows})!=1 or any(r['layout']!='both' for r in rows):
        return False
    needed={arm+'_'+k for arm in ex.BYPASS for k in ex.scenarios(arm)}|{'avoid_plus','avoid_minus'}
    return {r['kind'] for r in rows}==needed and all(r['passed']==1 and r['started']==1 and r['device']==0
            and r['reason']=='none' for r in rows)


def evaluate(root,out):
    rows=read(out/'任务.csv')
    index={(r['layout'],r['site'],r['kind']):r for r in rows}
    require(len(index)==len(rows)==210,'missing')
    tests=[]
    for mode in ('old',*CONFIG):
        cfg=load((root/mode if mode!='old' else OLD/'复验')/'设计.json')
        for s,k,a in sorted(cfg['jobs']+cfg['rejected']):
            if k.split('_')[0] not in ex.BYPASS:continue
            r=index.get((mode,s,k))
            reason=cfg['closures'][s]['reason']
            require(bool(r)==([s,k,a] in cfg['jobs'])==(reason=='connected'),'denial')
            g=category(k)
            if r:
                p=(OLD if mode=='old' else root.parent)/r['source']
                require(r['trace']==sha(p) and r['first_ms']=='3000','misaligned')
                if g=='flank':require(int(r['world_valid']),'invalid stress')
            note=reasons(r) if r else [reason]
            ref=index.get(('old',s,k))
            def diff(key):
                if ref and r and ref[key] and r[key]:return float(r[key])-float(ref[key])
            tests.append(dict(layout=mode,site=s,kind=k,scenario=g,planned=1,started=int(bool(r)),device=0,
               returned=int(r['strict']) if r else 0,passed=int(not note),reason='|'.join(note) if note else 'none',
               outcome=r['reason'] if r else reason,trace=r['trace'] if r else None,
               old_trace=ref['trace'] if ref else None,old_passed=int(ref['passed']) if ref else None,
               old_overlap=ref['overlap_ms'] if ref else None,overlap_ms=r['overlap_ms'] if r else None,
               high_ms=r['high_ms'] if r else None,episodes=int(r['episodes']) if r else None,
               outside=int(r['outside']) if r else None,unneeded=int(r['unneeded']) if r else None,
               still=int(r['all_still']) if r else None,conflict=int(r['intersect']) if r else None,
               wall_ok=int(r['world_valid']) if r else None,
               center_mm=r['center_mm'] if r else None,gap_mm=r['gap_mm'] if r else None,
               circle_ms=r['circle_ms'] if r else None,center_delta=diff('center_mm'),gap_delta=diff('gap_mm'),
               extra_ms=diff('end_ms') if r and ref and int(r['strict']) and int(ref['strict']) else None))
    require(len(tests)==240,'schedule')
    save(out,'调度',tests)
    groups=[]
    for mode,scenario in dict.fromkeys((r['layout'],r['scenario']) for r in tests):
        data=[r for r in tests if r['layout']==mode and r['scenario']==scenario]
        runs=[r for r in data if r['started']]
        def total(k):return sum(r[k] for r in runs)
        def minimum(k):return min((float(r[k]) for r in runs if r[k]),default=None)
        delta=[r['extra_ms'] for r in runs if r['extra_ms'] is not None]
        paired=[r for r in runs if r['old_trace']]
        groups.append(dict(layout=mode,scenario=scenario,scheduled=len(data),started=len(runs),returned=total('returned'),
             passed=total('passed'),intersections=total('conflict'),outside=total('outside'),unneeded=total('unneeded'),
             late=sum(not r['still'] for r in runs),overlap=sum(float(r['overlap_ms'])>0 for r in runs),
             upper=sum(float(r['high_ms'])>0 for r in runs),overlap_ms=sum(float(r['overlap_ms']) for r in runs),
             min_gap=minimum('gap_mm'),min_center=minimum('center_mm'),invalid=sum(not r['wall_ok'] for r in runs),
             close=sum(float(r['circle_ms'] or 0)>0 for r in runs),paired=len(paired),
             gained=sum(r['passed']>r['old_passed'] for r in paired),lost=sum(r['passed']<r['old_passed'] for r in paired),
             times=len(delta),delta=median(delta) if delta else None))
    save(out,'分组',groups)
    routes=[]
    for site in run.SITES:
        batch=[r for r in tests if r['site']==site and r['layout']=='both']
        go=release(batch)
        routes.append(dict(site=site,scheduled=len(batch),started=sum(r['started'] for r in batch),
            returned=sum(r['returned'] for r in batch),ordinary=sum(r['passed'] for r in batch if r['scenario']!='flank'),
            stress=sum(r['passed'] for r in batch if r['scenario']=='flank'),device=0,
            verdict='NEXT_OFFLINE_TEST' if go else 'REVIEW',
            reason='|'.join(sorted({k for r in batch for k in r['reason'].split('|') if k!='none'})) or 'none'))
    save(out,'路线',routes)
    for r in groups:print(*r.values())


if __name__=='__main__':evaluate(*map(Path,sys.argv[1:3]))
