"""Summarise only complete evidence. Never turn missing encounters into braking successes."""
from pathlib import Path
import statistics,sys
from s2r_refuge.verdict import stats,read
from .study import load,require,planner,scenarios
from .audit import save


def gate(rows,connected):
    if not connected:return 'NO_ROUTE'
    keys={'avoid_'+k[0] for k in scenarios('avoid')}
    if (len(rows)!=len(keys) or {r['kind'] for r in rows}!=keys or
        len({r['site'] for r in rows})!=1 or any(r['route']!='avoid' for r in rows)):
        return 'INCOMPLETE'
    bad={r['kind'] for r in rows if str(r['usable'])!='1'}
    if 'avoid_clear' in bad:return 'EMPTY'
    if bad-{'avoid_right','avoid_left'}:return 'LANE'
    if bad:return 'UNMARKED'
    return 'OFFLINE_ONLY'


def report(rows):
    encountered=[r for r in rows if int(r['episodes'])]
    margins=[float(r['stable_margin_ms']) for r in encountered if r['stable_margin_ms']]
    return dict(**stats(rows),entered=len(encountered),still=sum(int(r['all_still']) for r in encountered),
        margin_n=len(margins),median_margin_ms=statistics.median(margins) if margins else None,
        masked=sum(int(r['masked_range'])>0 for r in rows),
        mean_end_ms=statistics.mean(int(r['end_ms']) for r in rows),
        **{k:sum(int(r[k]) for r in rows) for k in ['full_frames','partial_frames','lost_frames','restarts','holds']})


def compare(a,b):
    require(all(a[k]==b[k] for k in ('reference','side','speed','slot','site','phase','expected_ms')),'pair clock')
    def diff(k):
        if a[k] and b[k]:return float(b[k])-float(a[k])
    return dict(site=a['site'],treatment=a['route']+'_'+b['route'],speed=a['speed'],slot=a['slot'],
        reference=a['reference'],before=a['trace'],after=b['trace'],first=a['kind'],second=b['kind'],
        gain=int(b['usable'])-int(a['usable']),time_ms=diff('end_ms'),length_m=diff('length_m'),
        seen_ms=diff('raw_seen_ms'),margin_ms=diff('stable_margin_ms'),overlap_ms=diff('overlap_ms'),
        entered_before=int(a['episodes'])>0,entered_after=int(b['episodes'])>0)


def evaluate(root,out,source):
    groups=[];allrows=[];dispatch=[];pairs=[];gates=[]
    for tag,folder,check,count,deny in [('main','实验','核验',400,112),('slow','慢行','降速核验',80,0)]:
        design=load(source/folder/'设计.json')
        rows=read(root/check/'任务.csv')
        require(len(rows)==len(design['jobs'])==count and len(design['rejected'])==deny,'coverage')
        for r,(s,k,a) in zip(rows,design['jobs'],strict=True):
            require((r['site'],r['kind'],r['arm'])==(s,k,a) and r['truncated']=='0','identity')
            dispatch.append(dict(batch=tag,site=s,kind=k,started=1,trace=r['trace'],outcome=r['result'],usable=r['usable'],device=0))
        for r in design['rejected']:
            dispatch.append(dict(batch=tag,site=r['site'],kind=r['kind'],started=0,trace='',outcome=r['reason'],usable=0,device=0))
        allrows.extend(rows)
    require(len({(r['batch'],r['site'],r['kind']) for r in dispatch})==592,'duplicate')
    for s in planner.SITES:
        row=[r for r in allrows if r['site']==s and r['route']=='avoid']
        connected=bool(design['closures'][s]['legs'])
        require(len(row)==7*connected,'route coverage')
        reason=gate(row,connected)
        gates.append(dict(site=s,connected=int(connected),decision=reason,device=0,
            result='OFFLINE_ONLY' if reason=='OFFLINE_ONLY' else 'REVIEW',approved=int(reason=='OFFLINE_ONLY'),
            **stats(row)))
    for route in ('direct','wide','avoid','crawl'):
        for phase in ('empty','lane','unmarked'):
            data=[r for r in allrows if r['route']==route and r['phase']==phase]
            if not data:continue
            for speed in (['any','0.8','1.25'] if phase=='lane' else ['any']):
                sub=[r for r in data if speed=='any' or r['speed']==speed]
                groups.append(dict(route=route,phase=phase,speed=speed,**report(sub)))
    lookup={(r['site'],r['route'],r['slot'],r['speed']):r for r in allrows}
    require(len(lookup)==480,'unique cases')
    for (site,route,slot,speed),r in lookup.items():
        if r['phase']!='lane' or route=='direct':continue
        baseline='wide' if route=='crawl' else 'direct'
        pairs.append(compare(lookup[site,baseline,slot,speed],r))
    require(len(pairs)==256 and sum(g['runs'] for g in groups if g['speed']=='any')==480,'missing')
    out.mkdir()
    for name,data in [('调度',dispatch),('路线',gates),('配对',pairs),('分组',groups)]:save(out,name,data)
    for g in groups:print(*(g[k] for k in ('route','phase','speed','runs','returned','usable','entered','still','overlap','intersect','outside','masked','lost_frames')))
    for t in sorted({r['treatment'] for r in pairs}):
        p=[r for r in pairs if r['treatment']==t]
        print(t,len(p),sum(r['gain']==1 for r in p),sum(r['gain']==-1 for r in p),statistics.median(r['time_ms'] for r in p))


if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3] if len(sys.argv)>3 else sys.argv[1]))
