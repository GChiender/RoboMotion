"""Check all new trials with the previous 48-map scorer and an extra floor clearance bound."""
import sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_jointloop import audit
from .sites import md,layouts,validate,require
from .sites_run import matrix,table,offline


def lower(scene,xy):
    """Conservative lower bound along 20 ms centreline chords using 1-Lipschitz distance."""
    x,y=xy.T
    w,h=scene['size']
    d=np.minimum.reduce([x,y,w-x,h-y])
    for l,b,r,t,_ in scene['boxes']:
        dx=np.maximum(np.maximum(l-x,x-r),0.)
        dy=np.maximum(np.maximum(b-y,y-t),0.)
        d=np.minimum(d,np.hypot(dx,dy))
    return float(min((d[:-1]+d[1:]-np.linalg.norm(np.diff(xy,axis=0),axis=1))*.5))


def success(v):
    return bool(v['reason']=='complete' and v['panels']==3 and v['ack']==v['steps']
            and v['restarts']==1 and v['final_still'] and v['valid_return'] and v['valid_ids']
            and v['bound_m']>=.67 and not any(v[k] for k in ('bad_resume','unsafe','false_ack','collision','issue')))


def verify_source(root):
    fp=root/'main'
    design=audit.read(fp/'design.json')
    spec=audit.read(root/'地图.json')
    require(spec=={r['id']:dict(label=r['name'],**r) for r in layouts()},'map changed')
    require(md.sha(root/'地图.json')==design['maps'],'freeze')
    expected=[[s['id'],*args] for _,s,*args in matrix(fp)]
    require(design['tasks']==expected,'matrix')
    for name,digest in design['code'].items():
        base=Path(__file__) if name.startswith('sites') else Path(md.__file__)
        require(md.sha(base.with_name(name))==digest,'code changed')
    allrows=audit.read(fp/'results.json')
    require([r['name'] for r in allrows]==['_'.join((s,m,t,z)) for s,t,m,z,_ in expected],'missing or reordered')
    return allrows


def check(root):
    trials=[];restarts=[];replies=[];out=[];panel=[]
    items=verify_source(root)
    plans={r['layout']:r for r in validate(layouts())}
    catalog={r['id']:r for r in layouts()}
    for item in items:
        name=item['name']
        path=root/'main'/name
        # Only provide the additional map lookup. The audit code and all thresholds stay unchanged.
        with patch.object(audit,'layouts',layouts):
            v,rest,tests=audit.score((root,'main',item))
        doc=audit.read(path/'review.json')
        site=catalog[v['scene']]
        counts,expected=md.gc.plan(site)
        require(json.loads(json.dumps(expected))==doc['tasks'],'task change')
        with np.load(path/'trace.npz') as data:
            xy=np.vstack([data['warm'][:,:2],data['plant'][:,:2]])
            v['bound_m']=lower(site,xy)
            v['path_m']=float(np.sum(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
            v['return_m']=float(np.linalg.norm(xy[-1]-site['start']))
        reply=doc['replies']
        accepts=[t['action_id'] for t in doc['events'] if t['status']=='ACCEPTED']
        ids=[r['id'] for r in reply]
        v['valid_ids']=bool(ids==accepts and len(set(ids))==len(ids) and
              [r['index'] for r in reply]==list(range(len(ids))) and all(r['accepted'] for r in reply))
        v['valid_return']=bool(doc['events'][-1]['complete'] and v['return_m']<=.08 and
              [r['station'] for r in doc['checks']]==[1,2,3] and
              all(r['predicted']==r['expected'] for r in doc['checks']))
        v['passed']=success(v)
        trials.append(v);restarts.extend(rest);replies.extend(tests)
        for r in doc['checks']:
            image=path/f"station{r['station']}.png"
            panel.append(dict(name=name,**r,path=image.relative_to(root).as_posix(),sha256=md.sha(image)))
        out.append(dict(**plans[v['scene']],model=v['model'],duration_s=v['duration_ms']*.001,
            reason=v['reason'],panels=v['panels'],alarms=v['alarms'],ack=v['ack'],
            worst_m=max([t['m'] for t in tests if t['accepted']],default=None),
            stop_ms=v['stop_ms'],excursion_mm=v['excursion_mm'],peak_nm=v['peak_nm'],
            over60_steps=v['over60_steps'],path=(path/'trace.npz').relative_to(root).as_posix(),
            bound_m=v['bound_m'],path_m=v['path_m'],return_m=v['return_m'],passed=int(v['passed'])))
    return {'逐次':trials,'恢复':restarts,'回执':replies,'面板':panel,'新增双模型':sorted(out,key=lambda r:(r['layout'],r['model']!='sr9'))}


def run(root):
    data=check(root)
    for key,rows in data.items():
        print(key,len(rows))
        table(root/(key+'.csv'),rows)
    report=data['新增双模型']
    print('completed',sum(r['passed'] for r in report),len(report))
    for r in report:
        print(r['layout'],r['model'],r['reason'],r['ack'],r['alarms'],r['bound_m'],r['peak_nm'],r['passed'])


if __name__=='__main__':
    offline()
    run(Path(sys.argv[1]))
