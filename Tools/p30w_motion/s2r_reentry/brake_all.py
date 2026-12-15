"""Re-score the locked pilot and all remaining standard layouts without changing the selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from statistics import median

from s2r_crossing import grade
from . import brake,brake_extra,brake_score,brake_loss
from .brake import BASE,require,load,sha,write


def group(pairs):
    """Pairs may both gain and lose approvals even when the final count is unchanged."""
    if not pairs:raise ValueError('empty split')
    saved=[p['completion_delta'] for p in pairs if p['completion_delta'] is not None]
    return dict(sites=len({p['site'] for p in pairs}),count=len(pairs),
                before=sum(p['old_passed'] for p in pairs),after=sum(p['passed'] for p in pairs),
                restored=sum(p['old_passed']<p['passed'] for p in pairs),
                lost=sum(p['old_passed']>p['passed'] for p in pairs),
                peak_worse=sum(p['peak_deg']>p['old_peak_deg'] for p in pairs),
                old_median_peak_deg=median(p['old_peak_deg'] for p in pairs),
                median_peak_deg=median(p['peak_deg'] for p in pairs),
                old_max_peak_deg=max(p['old_peak_deg'] for p in pairs),
                max_peak_deg=max(p['peak_deg'] for p in pairs),
                common_complete=len(saved),median_saved_ms=median(saved) if saved else None,
                slower=sum(n<0 for n in saved))


def one(job):
    root,d,rec,old,split=job
    pair,arms,_=brake_score.evaluate(root,d,rec,old)
    a,b=arms
    require(a['steps']==b['steps'] and pair['old_end_ms']==a['end_ms'],'action count or time')
    result=dict(split=split,**pair,peak_delta_deg=b['peak_deg']-a['peak_deg'],
                pass_delta=b['passed']-a['passed'],home_delta_mm=b['home_mm']-a['home_mm'])
    return result,[dict(split=split,**r) for r in arms]


def prepare(pilot,extra):
    d,spec=brake.inputs()
    d2,extended=brake_extra.inputs()
    require(d==d2 and sha(pilot/'回执.json')==load(brake.ROOT/'正式/回执.json')['receipt'],
            'pilot receipt changed')
    old={tuple(rec['job']):rec for rec in load(BASE/'回执.json')
         if rec['job'][:2]==['standard','medium']}
    require(len(old)==96,'original roster')
    jobs={}
    for root,schedule,label in ((pilot,spec,'pilot'),(extra,extended,'extension')):
        require(load(root/'设计.json')==schedule,'source design')
        for j,rec in zip(schedule['jobs'],load(root/'回执.json'),strict=True):
            key=tuple(j)
            require(j==rec['result']['job'] and key not in jobs,'duplicate or reordered job')
            jobs[key]=root,d,rec,old[key],label
    require(jobs.keys()==old.keys(),'matched roster')
    return [jobs[k] for k in old]


def report(pilot,extra,dest,n):
    require(1<=n<=10,'worker count')
    jobs=prepare(pilot,extra)
    with ProcessPoolExecutor(n) as pool:
        combined=list(pool.map(one,jobs))
    pairs=[p for p,rows in combined]
    trajectories=[v for _,rows in combined for v in rows]
    proof=dict(device=False,mode='long',ticks=12,code=sha(Path(__file__)),
               pilot_lock=brake_extra.LOCK,extension_config=sha(extra/'设计.json'),
               extension_receipt=sha(extra/'回执.json'),original=brake.RECEIPT,
               roots=dict(base='task_p30w_s2r_clearview/main',pilot='task_p30w_s2r_reentry/brake',
                          extension='task_p30w_s2r_reentry/brake/扩展'))
    splits=[]
    for label,n in (('pilot',12),('extension',84),('all',96)):
        pp=[p for p in pairs if label=='all' or p['split']==label]
        rr=[r for r in trajectories if label=='all' or r['split']==label]
        require(len(pp)==n and len(rr)==2*n and all(r['mode']==('base','long')[i%2] for i,r in enumerate(rr)),
                'split alignment')
        proof[label]=brake_score.summary(pp,rr)
        if label=='pilot':
            pinned=load(brake.ROOT/'正式/回执.json')
            require(all(v==pinned[k] for k,v in proof[label].items()),'pilot result')
        for k in ('all','dynamic',*brake.KINDS):
            selected=[p for p in pp if (k=='all' or k=='dynamic' and p['kind']!='avoid_clear' or p['kind']==k)]
            splits.append(dict(split=label,condition=k,**group(selected)))
    tables={'全量对照.csv':pairs,'全量轨迹.csv':trajectories,'全量分组.csv':splits}
    losses=[]
    for job,(pair,rows) in zip(jobs,combined,strict=True):
        if pair['pass_delta']<0:
            losses.extend(brake_loss.detail(job[0],job[1],rows))
    proof['loss_review']=sha(Path(brake_loss.__file__))
    if losses:
        require(len(losses)==2*proof['all']['lost'],'lost cases')
        tables['退化停点.csv']=losses
    for f,rows in tables.items():
        grade.csv_out(dest/f,rows)
    proof['tables']={f:sha(dest/f) for f in tables}
    write(dest/'扩展回执.json',proof)
    print('aggregate',proof['all'],flush=True)


if __name__=='__main__':
    report(*(Path(p).resolve() for p in sys.argv[1:4]),int(sys.argv[4]))
