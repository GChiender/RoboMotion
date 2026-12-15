"""All scheduled rows remain in the denominator, including unreachable destinations."""
from pathlib import Path
from collections import Counter
from statistics import median
import sys
from . import score
from .score import ex,phase,require,read,load,csv_out,sha,OLD,HERE


def index(rows,fields):
    keyed={tuple(r[k] for k in fields):r for r in rows}
    require(len(rows)==len(keyed),'duplicate')
    return keyed


def baseline():
    prior=[r for r in read(OLD/'对时/任务.csv') if r['branch']=='match']
    prior.extend(r for r in read(OLD/'核验/任务.csv') if r['branch']=='watch' and r['kind']=='clear')
    require(len(prior)==32,'reference count')
    return index(prior,('site','kind'))


def compare(root,summary,out):
    require(out.is_absolute(),'absolute path')
    cfg=load(root/'设计.json')
    prior=baseline()
    rows=read(summary/'任务.csv')
    runs=index(rows,('site','kind'))
    decisions=[]
    for s,name,a in sorted(cfg['jobs']+cfg['rejected']):
        arm,k=name.split('_')
        base=prior[s,k]
        plan=cfg['closures'][s]
        r=runs.get((s,name))
        blocked=[s,name,a] in cfg['rejected']
        require(blocked==(r is None) and blocked==(arm in ex.BYPASS and plan['status']=='REVIEW'),'missing')
        require(sha(OLD/base['source'])==base['trace'] and (not r or sha(root/r['source'].split('/',1)[1])==r['trace']),
                'source hash')
        require(not r or (r['expected_ms']==base['appearance_ms'] and r['provider']==base['provider']
                          and r['first_ms']==base['first_ms']=='3000'),'clock')
        reason='no route' if blocked else r['reason']
        flags=[]
        if reason!='complete':flags.append(reason)
        if r:
            for key,label in [('truncated','partial'),('intersect','geometry'),('overlap_ms','execution'),
                              ('high_ms','graph'),('missed','missed')]:
                if float(r[key]):flags.append(label)
            if int(r['episodes']) and not int(r['still500']):flags.append('stop')
            if arm in ex.BYPASS and not int(r['met_band']):flags.append('band')
            if not flags and not int(r['joint']):flags.append('other')
        require(bool(flags)==(blocked or not int(r['joint'])),'verdict')
        decisions.append(dict(site=s,branch=arm,condition=k,provider=base['provider'],scheduled=1,launched=int(not blocked),
                 outcome=reason,review='|'.join(flags) if flags else 'none',target=base['target'],device=0,
                 baseline=base['trace'],trace=r['trace'] if r else None,old_ms=base['overlap_ms'],
                 old_gap=base['gap_mm'],old_strict=base['strict'],old_steps=base['steps'],old_end_ms=base['end_ms'],
                 new_end_ms=r['end_ms'] if r else None,extra_ms=(int(r['end_ms'])-int(base['end_ms'])
                          if r and int(r['strict']) and int(base['strict']) else None),
                 completed=r['strict'] if r else 0,passed=r['joint'] if r else 0,
                 gap_mm=r['gap_mm'] if r else None,conflict=r['intersect'] if r else None,
                 high_ms=r['high_ms'] if r else None,enabled_ms=r['overlap_ms'] if r else None))
    require(len(decisions)==104 and len(runs)==97,'count')
    csv_out(out/'调度.csv',decisions)
    gates=[]
    for s in ex.run.SITES:
        for arm in ex.ARMS:
            g=[r for r in decisions if r['site']==s and r['branch']==arm]
            ok=sum(int(r['passed']) for r in g)
            status='REVIEW' if ok<len(g) else 'NEXT_OFFLINE_TEST'
            gates.append(dict(site=s,branch=arm,scheduled=len(g),launched=sum(r['launched'] for r in g),
                 completed=sum(int(r['completed']) for r in g),passed=ok,
                 status=status,device=0,reason='|'.join(sorted(set(f for v in g for f in v['review'].split('|') if f!='none'))) or 'none'))
    csv_out(out/'路线.csv',gates)
    summary=[]
    for arm,k in [(x,True) for x in ex.ARMS]+[('avoid',False)]:
        data=[v for v in decisions if v['branch']==arm and int(v['target'])==k]
        started=[v for v in data if v['launched']]
        gaps=[float(v['gap_mm']) for v in started if v['gap_mm']]
        diffs=[v['extra_ms'] for v in started if v['extra_ms'] is not None]
        summary.append(dict(branch=arm,target=int(k),scheduled=len(data),launched=len(started),
             completed=sum(int(v['completed']) for v in started),passed=sum(int(v['passed']) for v in started),
             baseline_intersections=sum(float(v['old_gap'])<=0 for v in started if v['old_gap']),
             intersections=sum(int(v['conflict']) for v in started),min_gap_mm=min(gaps,default=None),
             overlap=sum(float(v['enabled_ms'])>0 for v in started),high=sum(float(v['high_ms'])>0 for v in started),
             matched_durations=len(diffs),delta_ms=median(diffs) if diffs else None))
    csv_out(out/'分组.csv',summary)
    for r in summary:print(r)


def align_review(old,new,t,origin,local):
    events=list(old['events'])
    ids=[k for k,e in enumerate(events) if e['ms']==t]
    require(len(ids)==1,'no reset')
    i=ids[0]
    e=events[i]
    require(e['status']=='HOLD' and e['current_clear'] and e['reason']=='wait_clear' and
            not e['permit'] and origin<local<=t,'original credit')
    events[i]=dict(e,reason='occluded',current_clear=False,stale_credit=[origin,local])
    require(dict(old,events=events)==new,'other event changed')


def credit(first,final,results,out):
    cfg=load(first/'设计.json')
    after=load(final/'设计.json')
    require({k:v for k,v in cfg.items() if k!='changes'}=={k:v for k,v in after.items() if k!='changes'},'design drift')
    rows=index(read(results/'任务.csv'),('site','kind'))
    change=[]
    for s,k,a in cfg['jobs']:
        p=first/k/a/(s+'-run.json')
        old=load(p) if p.is_file() else None
        new=load(final/k/a/p.name)
        r=rows[s,k]
        if old:
            require(old['pose']==sha(first/k/a/(s+'-body.npz')) and old['record']==ex.e.receipts.receipt(first/k/a,s,'mask'),'old recording')
            if int(r['reset_count']):
                require(int(r['reset_count'])==1 and old!=new and
                    dict(old,record=dict(old['record'],result=new['record']['result']))==new,'motion changed')
                path=Path(r['source'].split('/',1)[1]).with_name('review.json')
                align_review(load(first/path),load(final/path),int(r['reset_at']),int(r['reset_old']),int(r['reset_new']))
            else:require(old==new,'difference in a working run')
        else:
            require(int(r['reset_count'])>0,'non-reproduced failure')
        change.append(dict(site=s,kind=k,was_complete_record=int(old is not None),same=int(old==new),
            same_physics=int(bool(old and old['pose']==new['pose'] and old['record']['trace']==new['record']['trace'])),
            old_result=old['record']['result'] if old else None,new_result=new['record']['result'],
            old_sha=old['record']['trace'] if old else None,trace=new['record']['trace'],
            at=r['reset_at'],invalidated=r['reset_old'],new_since=r['reset_new'],resume=r['last_resume_ms']))
    csv_out(out/'重置.csv',change)
    print('prior completed records',sum(x['same'] for x in change))


if __name__=='__main__':
    root,summary,out=map(Path,sys.argv[1:4])
    compare(root,summary,out)
    if len(sys.argv)>4:credit(Path(sys.argv[4]),root,summary,out)
