"""Retrospective control checks, distinct from H1–H4 causal screens."""
from math import isfinite,atan2,sin,cos
from statistics import mean
from .motion_review import (HERE,read,save,write,json,Path,sys,check,TRAIN,TEST,AXES,GROUPS,
    roster,unique,avg,absolute,sha)
from .motion_delay_run import ARMS,pins,freeze

def same(a,b):
    check(isfinite(a) and isfinite(b) and abs(a-b)<1.e-11,'timing identity')

def audit(dest):
    check(json.loads((HERE/'delay.json').read_text())==pins() and
          json.loads((dest/'反馈冻结.json').read_text())==freeze(dest),'H5 freeze')
    for name in ('反馈','校时'):
        check(read(dest/(name+'C组.csv'))==[r for r in read(dest/(name+'.csv')) if r['key'] in TRAIN],
              'H5 C rows')
    rows=unique(read(dest/'校时.csv'),('key','lead','arm'),roster(ARMS))
    axes=unique(read(dest/'反馈.csv'),('key','lead','axis'),roster(AXES))
    anchors={(r['key'],r['lead'],r['arm']):r for r in read(dest/'回放.csv') if r['arm'] in ARMS[:2]}
    for i,r in rows.items():
        ref=anchors[i[:2]+('base',)]
        late=i[2] in ARMS[2:]
        check(all(ref[k]==r[k] for k in ('seed','target','measured')) and r['left']==ref['feedback']
             and int(r['left'])<=int(r['seed'])<int(r['right'])
             and int(r['uses_after'])==int(late) and r['latest']==r['right' if late else 'left'],
             'timing causality')
        if not late:
            check(all(anchors[i][k]==r[k] for k in ('trace','err','sim')),'causal control')
        same(float(r['sim'])-float(r['measured']),float(r['err']))
        same(abs(float(r['err'])),float(r['abs_deg']))
    def wrap(x):
        return atan2(sin(x),cos(x))
    for i,r in axes.items():
        check(all(r[k]==rows[(*i[:2],a)][k] for k in ('seed','left','right','age_ns','span_ns','raw')
                  for a in ARMS),'source pair')
        age=int(r['age_ns'])
        span=int(r['span_ns'])
        check(age==int(r['seed'])-int(r['left']) and 0<=age<span<=4_000_000 and
              span==int(r['right'])-int(r['left']),'duration')
        q,v,q1,v1=(float(r[k]) for k in ('q','v','q1','v1'))
        exp=q+v*age*1.e-9
        post=q+wrap(q1-q)*age/span
        same(exp,float(r['prediction']))
        same(post,float(r['interp']))
        same(v+(v1-v)*age/span,float(r['interp_v']))
        same(wrap(q-q1),float(r['held_err']))
        same(wrap(q+v*span*1.e-9-q1),float(r['next_err']))
        same(wrap(exp-post),float(r['interp_err']))
    return rows,axes

def summarize(dest):
    rows,axes=audit(dest)
    schedules=[]
    details=[]
    for group,keys in {**GROUPS,'All':TRAIN+TEST}.items():
        for a in (*AXES,'leg','wheel'):
            data=[r for (k,lead,axis),r in axes.items() if k in keys and a in (axis,r['group'])]
            details.append(dict(group=group,axis=a,n=len(data),held=absolute(data,'held_err'),
                 next=absolute(data,'next_err'),interp=absolute(data,'interp_err'),
                 improved=sum(abs(float(r['next_err']))<abs(float(r['held_err'])) for r in data),
                 worst=max(abs(float(r['next_err'])) for r in data)))
        for arm in ARMS:
            data=[r for (k,_,a),r in rows.items() if k in keys and a==arm]
            pairs=[rows[r['key'],r['lead'],'base'] for r in data]
            schedules.append(dict(group=group,arm=arm,n=len(data),uses_after=int(arm in ARMS[2:]),
                mae=absolute(data,'err'),peak=max(float(r['abs_deg']) for r in data),
                improved=sum(float(r['abs_deg'])<float(p['abs_deg']) for r,p in zip(data,pairs,strict=True)),
                mean_age_ms=avg(data,'age_ns')/1.e6,
                vs_advance=mean(abs(float(r['sim'])-float(rows[r['key'],r['lead'],'advance']['sim'])) for r in data)))
    meta=dict(segments=len(TRAIN+TEST),starts=len(rows)//len(ARMS),rollouts=len(rows),causal_repeat=len(rows)//2,
        future_controls=len(rows)//2,axes=len(axes),freeze=sha(dest/'反馈冻结.json'),pins=pins(),
        age_min_ms=min(int(r['age_ns']) for r in rows.values())/1.e6,
        age_max_ms=max(int(r['age_ns']) for r in rows.values())/1.e6,
        max_step_ms=max(int(r['span_ns']) for r in rows.values())/1.e6,
        observed_before_design=True,independent=False,tuned=False,adopted=False)
    return {'反馈汇总':details,'校时汇总':schedules},meta

def run(dest,create=False):
    data,meta=summarize(dest)
    if create:
        for name,rows in data.items():save(dest/(name+'.csv'),rows)
        write(dest/'校时核对.json',meta)
    for name,rows in data.items():
        check(read(dest/(name+'.csv'))==[{k:str(v) for k,v in row.items()} for row in rows],name)
    check(json.loads((dest/'校时核对.json').read_text())==meta,'timing summary')
    print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:]==['--write'])
