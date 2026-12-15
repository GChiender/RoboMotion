"""Disentangle crossing timeouts from late route rejections and archive the review."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from .grade_check import verify,groups,export,require,sha,write
from .grade import CASES

LABEL={'cold_start':'开场未稳','late_stop':'穿越停稳超时','arrival_unconfirmed':'到点超限',
       'not_stopped_in_route':'途中未稳'}


def flags(reason,stop):
    return (['late_stop'] if stop is not None and stop>2200 else [])+([] if reason=='measured' else [reason])


def diagnose(root,row):
    path=root/row['trace']
    doc=json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as f:
        q=f['plant']
        u=f['command']
    with np.load(path.with_suffix('.contact.npz')) as f:
        x=f['zone_x'][-len(q):]
        mu=f['mu'][-len(q):]
        load=f['load'][-len(q):]
    issues=flags(row['reason'],row['stop_ms'])
    require(bool(issues)==(not row['grade_pass']),'unclassified rejection')
    detail=[]
    begin=doc['result']['trigger_ms']
    if begin is not None:
        confirm=next(e for e in doc['events'] if e['ms']>=begin and e['stop'])
        require(confirm['ms']-begin==row['stop_ms'],'HOLD interval')
        i,j=begin//20,confirm['ms']//20
        require(not u[i+10:j].any(),'active SE2 after 0.2 s braking')
        for e in doc['events']:
            if begin<=e['ms']<=confirm['ms']:
                k=e['ms']//20
                speed=np.linalg.norm(q[k-25:k,7:9],axis=1).max()
                omega=abs(q[k-25:k,12]).max()
                require(e['stop']==bool(speed<=.01 and omega<=.05),'stop truth')
        if 'late_stop' in issues:
            k=i+110
            detail.append(dict(case=row['case'],layout=row['layout'],cause='late_stop',label=LABEL['late_stop'],
                ms=begin+2200,task=1,velocity_mm_s=float(np.linalg.norm(q[k-25:k,7:9],axis=1).max()*1000),
                omega_rad_s=float(abs(q[k-25:k,12]).max()),position_mm=None,yaw_deg=None,stop_ms=row['stop_ms'],
                max_wheel_x_m=float(x[i:j].max()),low_wheels=int(((mu[i:j]==.15)&(load[i:j]>0)).any(0).sum())))
    if row['review_ms'] is not None:
        k=row['review_ms']//20
        key=row['reason']
        detail.append(dict(case=row['case'],layout=row['layout'],cause=key,label=LABEL[key],
            ms=row['review_ms'],task=row['review_action'],velocity_mm_s=row['review_mm_s'],
            omega_rad_s=row['review_omega'],position_mm=row['first_rejected_mm'],yaw_deg=row['first_rejected_deg'],
            stop_ms=None,max_wheel_x_m=float(x[:max(k,1)].max()),
            low_wheels=int(((mu[:k]==.15)&(load[:k]>0)).any(0).sum())))
    assert [d['cause'] for d in detail]==issues
    row.update(outcome='、'.join(LABEL[i] for i in issues) or '通过',
               late_stop=int('late_stop' in issues),first_fault_ms=detail[0]['ms'] if detail else None)
    return detail


def report(root):
    rows,replies,wheels=verify(root)
    table=groups(rows)
    require(table==json.loads((root/'核验/汇总.json').read_text()),'summary')
    for key,items in [('逐试次',rows),('逐回执',replies),('轮地接触',wheels)]:
        with (root/'核验'/(key+'.csv')).open(encoding='utf-8-sig') as f:
            archived=list(csv.DictReader(f))
        assert archived==[{k:'' if v is None else str(v) for k,v in row.items()} for row in items]
    faults=[]
    for row in rows:
        faults.extend(diagnose(root,row))
    results=Counter(f['cause'] for f in faults)
    data=[]
    for case in table:
        items=[v for v in rows if v['case']==case]
        r=items[0]
        passed='、'.join(v['layout'] for v in items if v['grade_pass']) or '无'
        if len([v for v in items if v['grade_pass']])==6:passed='全部'
        data.append(dict(case=case,warm_s=r['warm_s'],slope_deg=r['slope_deg'],band=r['band'],
            routes=sum(v['complete'] for v in items),strict=sum(v['grade_pass'] for v in items),
            late=sum(v['late_stop'] for v in items),passed=passed))
    print(results,flush=True)
    for d in data:print(d,flush=True)
    for k in ('velocity_mm_s','max_wheel_x_m','low_wheels'):
        print(k,[f[k] for f in faults if f['cause']=='late_stop'])
    export(root/'逐试次.csv',rows)
    export(root/'触发分解.csv',faults)
    export(root/'按条件.csv',data)
    write(root/'总计.json',dict(runs=len(rows),routes=sum(r['complete'] for r in rows),
         passed=sum(r['grade_pass'] for r in rows),failure_counts=results,
         note='A late stop may precede a rejection. Check grade_pass and outcome in 逐试次.csv.',
         inputs={p.name:sha(p) for p in Path(__file__).parent.glob('grade*.py')}))


def seal(root):
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    with (root/'SHA256SUMS').open('x') as f:
        for p in paths:f.write(sha(p)+'  '+p.relative_to(root).as_posix()+'\n')


if __name__=='__main__':{'report':report,'seal':seal}[sys.argv[1]](Path(sys.argv[2]))
