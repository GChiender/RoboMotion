"""Summaries distinguish intent, adapted permission, executed motion and individual gates."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .study import load,sha,require,read,save,OLD,HERE,world
from .clocks import TIMES
SOURCES=('前停核验','分段核验','异时核验')
PREFIX='视觉/盲区前停01/'
PARENT='视觉/停车响应01/'
def yes(row,key):return int(float(row[key] or 0))
def series(row):
    if row['batch']=='original':return row['strategy']
    if row['batch']=='known-native':return 'waypoint'
    return 'held_'+row['strategy']

def decision(group):
    if not group or len({r['site'] for r in group})!=1 or group[0]['site'] not in world.FULL:return 'INVALID'
    if any(yes(r,'device') for r in group):return 'INVALID'
    s=group[0]['site']
    expected={('split',0,'avoid_'+k) for k in ('clear','left','right','minusfast','minusslow','plusfast','plusslow')}
    expected.update(('held_wait',t,'avoid_'+k) for i,t in enumerate(TIMES) if s in world.FULL[i%2::2] for k in ('clear','left','right'))
    if len(group)!=len(expected) or {(r['branch_id'],yes(r,'onset'),r['kind']) for r in group}!=expected:return 'INCOMPLETE'
    if any(not yes(r,'chosen') for r in group):return 'MOTION_REVIEW'
    if any(not yes(r,'strict_both') for r in group):return 'INTENT_REVIEW'
    if any(not yes(r,'all_layers_500') for r in group):return 'BEFORE_ENTRY_REVIEW'
    return 'SIMULATION_ONLY'

def expand(root,part,ref=None):
    entries=defaultdict(list)
    for hit in read(root/part/'入区.csv'):
        entries[tuple(hit[k] for k in ('batch','site','kind'))].append(hit)
    names='batch strategy site kind phase reason signed chosen strict_both upstream_ms high_ms overlap_ms all_still episodes entry_ms brake_ms planned_zero_ms confirmed_ms release_look_ms truncated review_ms post_review_nonzero end_ms home_mm heading_deg source trace device'.split()
    for item in read(root/part/'任务.csv'):
        r={k:item[k] for k in names};name=series(r)
        onset=int(r['batch'].split('-')[0]) if name.startswith('held_') else 0
        events=entries[r['batch'],r['site'],r['kind']]
        require(len(events)==yes(r,'episodes'),'entries')
        p=(ref or root)/r["source"]
        require(p.resolve()==p and p.is_relative_to(ref or root) and sha(p)==r['trace'],'evidence')
        log=load(p.with_name('review.json'));ev=log['events']
        t=np.array([e['ms'] for e in ev])
        upstream=np.array([e['status'] in ('RUNNING','ACCEPTED') for e in ev],bool)
        prior=[]
        for hit in events:
            at=float(hit['start']);checks=np.arange(int(at//20)-25,int(np.ceil(at/20)))*20
            prior.append(int(not np.any(upstream[np.searchsorted(t,checks,'right')-1])))
        r.update(onset=onset,branch_id=name,completed=int(r['reason']=='complete'),
            veto_turns_ms=float(r['upstream_ms'])-float(r['high_ms']),
            all_layers_500=int(yes(r,'strict_both') and all(prior)),clean_lead=int(all(prior)),post_ms=20*yes(r,'post_review_nonzero'))
        yield r

def pair(tag,b,a):
    require((b['site'],b['kind'])==(a['site'],a['kind']),'mismatch')
    return dict(test=tag,site=a['site'],kind=a['kind'],phase=a['phase'],onset=a['onset'],
        prior_path=PREFIX+b['source'] if 'branch_id' in b else PARENT+b['source'],current_path=PREFIX+a['source'],
        old_trace=b['trace'],trace=a['trace'],before=b['chosen'],after=a['chosen'],delta=yes(a,'chosen')-yes(b,'chosen'),
        before_ms=b['overlap_ms'],after_ms=a['overlap_ms'],ms_diff=yes(a,'end_ms')-yes(b,'end_ms'),
        prior_outcome=b['reason'],current_outcome=a['reason'],both_pass=int(yes(a,'chosen') and yes(b,'chosen')))

def totals(key,group):
    def count(field):return sum(yes(r,field) for r in group)
    def maxval(field):return max(float(r[field] or 0) for r in group)
    return dict(**key,runs=len(group),passed=count('chosen'),intent_pass=count('strict_both'),pre500=count('all_layers_500'),
        completed=count('completed'),signed=count('signed'),entries=count('episodes'),truncated=count('truncated'),
        entered=sum(yes(r,'episodes')>0 for r in group),failed_still=sum(yes(r,'episodes')>0 and not yes(r,'all_still') for r in group),
        max_upstream=maxval('upstream_ms'),max_output=maxval('high_ms'),max_exec=maxval('overlap_ms'),max_tail_ms=maxval('post_ms'))

def compile(root,out,ref=None):
    rows=[r for part in SOURCES for r in expand(root,part,ref)]
    groups=defaultdict(list);slots=defaultdict(list);dispatch=[];pairs=[]
    old=[r for r in read(OLD/'汇总/总表.csv') if r['strategy']=='base' and r['site'] in world.FULL]
    by={(r['branch_id'],r['site'],r['kind'],r['onset']):r for r in rows}
    require(len(rows)==len(by)==156 and len(old)==28,'size')
    for r in rows:
        name=r['branch_id'];groups[name,r['phase']].append(r)
        if name.startswith('held_') and r['phase']=='unmarked':slots[r['onset'],name].append(r)
        if name=='held_wait':pairs.append(pair('clock',by['held_native',r['site'],r['kind'],r['onset']],r))
    for b in old:
        w,s,n=[by[k,b['site'],b['kind'],0] for k in ('wait','split','waypoint')]
        pairs.extend([pair('wait_only',b,w),pair('waypoint_only',b,n),pair('add_waypoint',w,s),pair('add_wait',n,s)])
    for site in world.FULL:
        g=[r for r in rows if r['branch_id'] in ('split','held_wait') and r['site']==site]
        result=decision(g)
        require(result not in ('INVALID','INCOMPLETE'),'roster')
        dispatch.append(totals(dict(site=site,decision=result,device=0),g))
    require(len(pairs)==148 and len(slots)==12,'pairs')
    out.mkdir()
    for name,part in [('总表',rows),('配对',pairs),('调度',dispatch),
      ('分组',[totals(dict(branch_id=k,phase=p),v) for (k,p),v in groups.items()]),
      ('延时',[totals(dict(onset=t,branch_id=k),v) for (t,k),v in sorted(slots.items())])]:save(out,name,part)
if __name__=='__main__':compile(*map(Path,sys.argv[1:4]))
