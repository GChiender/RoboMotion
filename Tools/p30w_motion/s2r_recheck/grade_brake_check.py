"""Paired post-run scoring with explicit penetration and excitation checks."""
from pathlib import Path
from collections import Counter
import csv,json,sys
import numpy as np
from .grade_brake import (assess_speed,aggregate,rank,sha,write,export,require,unseen,
                          CAPS,PRIOR,TERRAINS)
from .grade_report import LABEL


def verdict(r):
    notes=[]
    if not r['stimulus']:
        notes.append('未触发横穿' if r['trigger_ms'] is None else '非首段横穿')
    if r['late']:
        notes.append(LABEL['late_stop'])
    if r['reason']!='measured':
        notes.append(LABEL.get(r['reason'],r['reason']))
    require(bool(notes)!=bool(r['strict']),'ambiguous result')
    return '、'.join(notes) or '通过'


def sensor_audit(base,stats):
    p=base/stats['trace']
    doc=json.loads(p.with_suffix('.json').read_text())
    with np.load(p) as src:
        q=src['plant']
        desired=src['requested']
        cmd=src['command']
        warm=src['warm_rates']
    with np.load(p.with_suffix('.contact.npz')) as z:
        load=z['load'][160:]
        effective=z['mu'][160:]
    # Independent ramp and stop reconstruction, including all observation bins.
    prev=np.vstack((np.zeros(3),cmd[:-1]))
    delta=np.array([.02,.02,.04])
    np.testing.assert_array_equal(cmd,prev+np.clip(desired-prev,-delta,delta))
    rates=np.vstack((warm,np.column_stack((np.hypot(*q[:,7:9].T),np.abs(q[:,12])))))
    for e in doc['events']:
        t=80+e['ms']//20
        x,y=rates[t-25:t].max(0)
        require(e['stop']==bool(x<=.01 and y<=.05),'unexpected stop state')
    stats.update(exposure='首段' if stats['stimulus'] else '后续段' if stats['trigger_ms'] else '无',
                 outcome=verdict(stats),first_low_ms=None,deadline_speed_mm_s=None,
                 deadline_rate_rad_s=None,trigger_task=None)
    inside=np.flatnonzero(((load>0)&(effective==.15)).any(1))
    if len(inside):stats['first_low_ms']=int(inside[0]+1)*20
    onset=stats['trigger_ms']
    if onset:
        truth=[e for e in doc['events'] if e['truth']]
        assert [e['ms'] for e in truth]==list(range(onset,onset+2200,200))
        stats['trigger_task']=truth[0]['requested']+1
        first=next(e for e in doc['events'] if e['ms']>=onset and e['stop'])
        require(first['ms']-onset==stats['stop_ms'],'stop unavailable')
        j=80+(onset+2200)//20
        r=rates[j-25:j].max(0)
        stats['deadline_speed_mm_s']=1000*r[0]
        stats['deadline_rate_rad_s']=r[1]
    return stats


def run(ref,root):
    plan=json.loads((root/'plan.json').read_text())
    frozen=json.loads((root/'frozen.json').read_text())
    check=json.loads((root/'check.json').read_text())
    require(sha(ref/'SHA256SUMS')==plan['source']==PRIOR,'prior')
    require(sha(root/'plan.json')==frozen['plan'] and sha(root/'frozen.json')==check['frozen'],'freeze')
    require(sha(Path(__file__).with_name('grade_brake.py'))==plan['script'],'speed program changed')
    scenes={s['id']:s for s in unseen()}
    baseline={}
    for r in json.loads((ref/'加长预热/runs.json').read_text()):
        if r['case'] not in TERRAINS:continue
        entry=dict(**r,terrain=r['case'],speed=200)
        row,_,_=assess_speed(ref/'加长预热',ref,scenes[r['id']],entry)
        baseline[(r['id'],r['case'])]=sensor_audit(ref,row)
    assert len(baseline)==24
    scored,comparison,replies,taps=[],[],[],[]
    for group,entries in [('train',frozen['training']),('check',check['trials'])]:
        ids=plan[group]
        assert len(entries)==(24 if group=='train' else 16)
        assert len(set((e['id'],e['case']) for e in entries))==len(entries)
        for entry in entries:
            scene,terrain=entry['id'],entry['terrain']
            assert scene in ids and terrain in TERRAINS
            if group=='check':
                side='up' if terrain.startswith('up') else 'down'
                require(entry['speed']==frozen['best'][side]['speed'],'picked by map')
            result,review,loads=assess_speed(root,ref,scenes[scene],entry)
            result=sensor_audit(root,result)
            result['split']=group
            scored.append(result)
            for records,target in [(review,replies),(loads,taps)]:
                for line in records:target.append(dict(line,case=entry['case'],split=group))
            old=baseline[(scene,terrain)]
            change={(0,1):'新增通过',(1,0):'退化',(0,0):'仍失败',(1,1):'保持通过'}
            pair=dict(split=group,terrain=terrain,layout=scene,speed=entry['speed'],
                    change=change[(old['strict'],result['strict'])])
            for item,suffix in ((old,'base'),(result,'new')):
                for k in ('outcome','strict','complete','stimulus','trigger_ms','trigger_speed','stop_ms',
                          'first_low_ms','review_ms','review_mm_s','first_rejected_mm','accepted','sim_s',
                          'max_accepted_mm','max_accepted_deg','peak_dev_mm','stop_m','trace'):
                    pair[suffix+'_'+k]=item[k]
            comparison.append(pair)
    stats=[aggregate(scored[:24],side,v) for side in ('up','down') for v in CAPS]
    assert stats==frozen['stats']
    for side in ('up','down'):
        assert max((r for r in stats if r['side']==side),key=rank)==frozen['best'][side]
    dest=root/'复验'
    dest.mkdir(exist_ok=True)
    def checked_save(path,rows):
        if not path.exists():
            return export(path,rows)
        with path.open(encoding='utf-8-sig') as f:
            readback=list(csv.DictReader(f))
        require(readback==[{k:('' if v is None else str(v)) for k,v in r.items()} for r in rows],
                'existing CSV does not match independent computation')
    checked_save(dest/'配对.csv',comparison)
    checked_save(dest/'逐试次.csv',scored)
    checked_save(dest/'原速对照.csv',list(baseline.values()))
    checked_save(dest/'逐回执.csv',replies)
    checked_save(dest/'轮地接触.csv',taps)
    summary=dict(program=sha(Path(__file__)),check=sha(root/'check.json'),frozen=check['frozen'],
        check_changes=Counter(p['change'] for p in comparison if p['split']=='check'),
        statuses=Counter(r['outcome'] for r in scored),**{k:sum(r[k] for r in scored) for k in
          ('steps','events','complete','strict','accepted','rejected','false_accept','false_reject',
           'stimulus','late','receipts','checks')})
    if (dest/'汇总.json').exists():
        require(json.loads((dest/'汇总.json').read_text())==summary,'aggregate changed')
    else:
        write(dest/'汇总.json',summary)
    print(summary)
    for p in comparison:
        if p['split']=='check':
            print(p['layout'],p['terrain'],p['change'],p['new_stop_ms'],p['new_outcome'])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
