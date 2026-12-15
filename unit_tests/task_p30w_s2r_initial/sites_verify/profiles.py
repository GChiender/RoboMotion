"""Compare archived closed-loop prefixes, wheel torque demand and old independent audit."""
import numpy as np
from pathlib import Path
import csv,sys,hashlib
from verify_sites import HERE,read,need,digest,sheet,write


def prefix(a,b):
    n=min(len(a),len(b))
    hit=np.where(np.any(a[:n]!=b[:n],axis=1))[0]
    return int(hit[0] if len(hit) else n)


def signature(x,n):
    need(len(x)>=n,'short prefix')
    return hashlib.sha256(np.ascontiguousarray(x[:n]).tobytes()).hexdigest()


def thin(x):
    # Display only. Measurements always use all archived frames.
    ids=np.r_[0,np.where(np.diff(np.floor(np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))/0.07),prepend=0))[0]+1]
    if ids[-1]!=len(x)-1 and np.linalg.norm(x[ids[-1]]-x[-1])>1e-7:ids=np.r_[ids,len(x)-1]
    return x[ids]


def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def load_trace(base,r):
    p=base/r['trace']
    need(digest(p)==r['trace_sha'],'trace hash')
    with np.load(p) as z:return np.hstack([z[k] for k in ('plant','torques','requested','command')])


def run(base,out):
    need(out.resolve().is_relative_to(HERE),'local output')
    records=rows(out/'逐圈.csv')
    rooms=read(out/'地图.json')
    previous=HERE.parents[1]/'task_p30w_s2r_jointloop/checkmap'
    sys.path.insert(0,str(previous))
    import checkmap
    checked={(r['layout'],r['model']):r for r in rows(previous/'full/逐圈.csv') if r['group']!='stress'}
    reference={g:{(r['layout'],r['model']):r for r in rows(base/p)} for g,p in (
               ('新增','新增巡检01/新增双模型.csv'),('原有','异步联调01/48图双模型.csv'))}
    logs=[];paths={};summary={}
    for r in records:
        k,m=r['id'],r['model']
        if r['checked']!='True':continue
        room=rooms[k]
        if r['cohort']=='原有':old=checked[k,m]
        else:
            p=Path(r['trace']).parent
            old,_,_=checkmap.analyze((base,str(p.parent),p.name,room))
        for name in ['center_m','length_m','proxy_gap_mm','points','home']:
            need(abs(float(r[name])-float(old[name]))<1e-7,'old verification '+name)
        need(old['trace_sha']==r['trace_sha'] and old['review_sha']==r['review_sha'],'input drift')
        z=load_trace(base,r)
        peak=float(max(z[:,45]))
        braking=float(max(z[:,46]))
        count=int(z[:,47].sum())
        indices=np.flatnonzero(z[:,47])
        ref=reference[r['cohort']][k,m]
        need(abs(peak-float(ref['peak_nm']))<1e-8 and count==float(ref['over60_steps']),'wheel demand')
        need(room['hash']==ref['geometry'],'geometry')
        need((z[:,45]>60.).tolist()==(z[:,47]>0).tolist(),'limit')
        item=dict(id=k,model=m,cohort=r['cohort'],peak_nm=peak,brake_nm=braking,excess_steps=count,
                 first_interval_start_ms=int(indices[0])*20 if count else None,
                 nearest_old='',common_s=0,**{f'prefix_{q}s':signature(z,50*q) for q in (1,5,10)})
        if r['cohort']=='新增':
            candidates=[v for v in logs if v['cohort']=='原有' and v['model']==m and v['prefix_1s']==item['prefix_1s']]
            for prior in candidates:
                prev=next(x for x in records if x['id']==prior['id'] and x['model']==m)
                dt=prefix(load_trace(base,prev),z)*.02
                if dt>item['common_s']:item.update(nearest_old=prior['id'],common_s=dt)
        logs.append(item)
        paths[k+'_'+m]=np.round(thin(z[:,:2]),4).tolist()
    for model in ('sr9','fit1'):
        a=[p for p in logs if p['model']==model]
        old=[p for p in a if p['cohort']=='原有']
        new=[p for p in a if p['cohort']=='新增']
        summary[model]={}
        for sec in [1,5,10]:
            key=f'prefix_{sec}s'
            summary[model][sec]=dict(unique=len(set(r[key] for r in a)),
                 same_as_old=sum(x[key] in {y[key] for y in old} for x in new))
    summary.update(exceed=sum(z['excess_steps'] for z in logs),
                   maps=sorted(set(z['id'] for z in logs if z['excess_steps'])),
                   crosschecked=len(logs),legacy_script=digest(previous/'checkmap.py'))
    sheet(out/'起步复用与轮端需求.csv',logs)
    write(out/'独立交叉核验.json',summary)
    print(summary)
    return paths


if __name__=='__main__':
    out=HERE/sys.argv[2]
    write(out/'图形轨迹.json',run(Path(sys.argv[1]),out))
