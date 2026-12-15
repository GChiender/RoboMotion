"""P46 only. Post-hoc timing and common angular misalignment challenges."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,math,sys,json
import numpy as np
from . import hold_replay as r,hold


def rotate(q,degrees):
    a=q.copy()
    w,x,y,z=a[3:7]
    h=math.radians(degrees)*.5
    c,s=math.cos(h),math.sin(h)
    a[3:7]=(c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w)
    return a


def rates(cases):
    total=len(cases)
    valid=sum(int(v) for v,_ in cases)
    accepted=sum(int(s) for _,s in cases)
    ta=sum(int(s and v) for v,s in cases)
    invalid=total-valid
    return dict(total=total,valid=valid,invalid=invalid,accepted=accepted,rejected=total-accepted,
        true_accept=ta,false_accept=accepted-ta,false_reject=valid-ta,correct_reject=invalid-accepted+ta,
        fa_rate=(accepted-ta)/invalid if invalid else None,fr_rate=(valid-ta)/valid if valid else None)


def check(job):
    source,room,model,age,bias=job
    folder=source/'natural'/('P46_'+model+'_flat_clean')
    doc=json.loads((folder/'review.json').read_text())
    _,target,yaw,_=doc['tasks'][len(doc['replies'])]
    goal=(*target,yaw)
    with np.load(source/'延续'/('natural_'+folder.name+'.npz'),allow_pickle=False) as a:q=a['pose_rates']
    virtual=q.copy() if not bias else np.array([rotate(s,bias) for s in q])
    gate=r.GeometryGate(room)
    rows=[]
    for t in range(3000,30601,20):
        j=t//20
        loc,_=r.stamp(t,j-age//20,virtual,goal,gate,room,17731+46)
        yes=loc['position'] and loc['heading']
        ref=r.judge(q,j,goal)
        rows.append(dict(model=model,age_ms=age,bias_deg=bias,elapsed_ms=t,
                         true_deg=ref['true_deg'],physical=ref['physical'],estimate_deg=loc['estimate_deg'],
                         geom_deg=loc['fit_deg'],pad=loc['pad_deg'],eligible=yes))
    return rows


def first(batch,condition):
    return next((x['elapsed_ms'] for x in batch if condition(x)),None)


def stats(batch,label):
    ref=batch[0]
    return dict(model=ref['model'],age_ms=ref['age_ms'],bias_deg=ref['bias_deg'],comparison=label,
            **rates([(x['physical'],x['eligible']) for x in batch]),
            first_reject_ms=first(batch,lambda x:not x['eligible']),
            last_eligible_ms=first(batch[::-1],lambda x:x['eligible']),
            first_bad_ms=first(batch,lambda x:not x['physical']),
            last_wrong_ms=first(batch[::-1],lambda x:x['eligible'] and not x['physical']))


def save(out,name,values,mode):
    if mode=='run':
        with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]))
            w.writeheader();w.writerows(values)
    elif mode=='verify':
        target=[{k:str(v) if v is not None else '' for k,v in row.items()} for row in values]
        r.need(target==r.csv_read(out/name),'changed '+name)
    else:raise ValueError('mode')


def truth(value):
    if value not in ('True','False'):raise ValueError(value)
    return value=='True'


def audit(out,prior,mode):
    raw=r.csv_read(out/'逐项.csv')
    core=[a for a in raw if a['case']=='all_present']
    ordered=list(dict.fromkeys(a['case'] for a in raw))
    r.need(len(core)==180 and len(raw)==len(core)*len(ordered),'incomplete comparison')
    grouped=[]
    for label in ordered:
        rows=[a for a in raw if a['case']==label]
        r.need(len(rows)==len(core),'unpaired condition')
        for a,b in zip(rows,core):
            r.need((a['source'],a['elapsed_ms'])==(b['source'],b['elapsed_ms']),'different clock')
            r.need(truth(a['expected'])==bool(label=='all_present' and truth(a['physical'])),'reference')
        for drop in ('none',*hold.FIELDS):
            cases=[]
            for a in rows:
                yes=all(truth(a[field]) for field in hold.FIELDS if field!=drop)
                if drop=='none':r.need(truth(a['eligible'])==yes,'inconsistent')
                cases.append((truth(a['expected']),yes))
            grouped.append(dict(case=label,omit=drop,**rates(cases)))
    save(out,'分条件与消融.csv',grouped,mode)
    fine=r.csv_read(out/'P46逐拍.csv')
    unique=[x for x in fine if x['source'].startswith('natural_')]
    dup=[x for x in fine if x['source'].startswith('covered_')]
    for x,y in zip(unique,dup,strict=True):
        r.need(all(x[k]==y[k] for k in x if k not in ('source','original')),'duplicated trajectory differed')
    room=next(s for s in r.layouts() if s['id']=='P46')
    chosen=[(100,0.),(40,0.),(20,0.),(100,-.6),(100,.6)]
    jobs=[(prior,room,m,age,bias) for m in ('sr9','fit1') for age,bias in chosen]
    table=[];details=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for batch in pool.map(check,jobs):
            rows=[a for a in unique if a['model']==batch[0]['model']]
            r.need(len(rows)==len(batch)==1381,'P46 denominator')
            if batch[0]['age_ms']==100 and batch[0]['bias_deg']==0.:
                for a,b in zip(rows,batch):
                    r.need(truth(a['eligible'])==b['eligible'] and truth(a['physical'])==b['physical']
                        and float(a['fit_deg'])==b['geom_deg'],'geometry-only control differed')
                raw_only=[dict(b,eligible=truth(a['raw_only'])) for a,b in zip(rows,batch)]
                table.append(stats(raw_only,'raw_depth_only'))
                current_only=[dict(b,eligible=float(a['estimate_deg'])<=5.) for a,b in zip(rows,batch)]
                table.append(stats(current_only,'odometry_only'))
                combined=[dict(b,eligible=truth(a['raw_only']) and float(a['estimate_deg'])<=5.)
                          for a,b in zip(rows,batch)]
                table.append(stats(combined,'without_padding'))
            table.append(stats(batch,'geometry_guard'))
            details.extend(batch)
    save(out,'时延偏角.csv',table,mode)
    save(out,'时延偏角逐拍.csv',details,mode)
    print(mode,len(grouped),len(table),len(details))
    for a in table:print(*(a[k] for k in ['model','age_ms','bias_deg','comparison','false_accept','false_reject','first_reject_ms','last_eligible_ms']))


if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
