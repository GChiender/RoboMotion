"""Three-way comparisons at the same physical goals. Never impute censored observations."""
from pathlib import Path
from collections import defaultdict
import math,sys
import numpy as np
from s2r_mission.branch import m,csv_out,read,require
from .trials import ARMS


def group(r):
    return r['cohort'] if r['model']=='sr9' else 'fit1'


def effect(before,after):
    require(all(before[k]==after[k] for k in ('step','inspect','target_x','target_y','heading')),'changed subtask')
    now=int(after['changed_ticks'])>0
    previous=int(after['previous'] or 0)
    lag=0 if now else (int(after['step'])-previous if previous else None)
    diff=lambda k:float(after[k])-float(before[k])
    result=dict(step=int(after['step']),inspect=int(after['inspect']),lag=lag,
             region='photo' if int(after['inspect']) else 'direct' if now else 'after' if previous else 'before',
             earlier=int(after['earlier_ticks']),changed=int(after['changed_ticks']),
             dt_ms=diff('ms'),xy_separation_mm=math.hypot(diff('x_mm'),diff('y_mm')),
             yaw_separation_deg=diff('yaw_deg'),speed_delta_mm_s=diff('stop_speed_mm_s'),
             slip_delta_mm=diff('zero_slip_mm'),error_delta_mm=diff('err_mm'),
             angle_delta_deg=abs(float(after['yaw_deg']))-abs(float(before['yaw_deg'])))
    if not now and not previous:
        require(not any(result[k] for k in ('dt_ms','xy_separation_mm','yaw_separation_deg','slip_delta_mm')),
                'unexplained pre-intervention difference')
    return result


def compare(runs,steps):
    site_map=defaultdict(dict);points=defaultdict(dict)
    for a in runs:
        key=a['model'],a['site']
        require(a['method'] not in site_map[key],'duplicate route')
        site_map[key][a['method']]=a
    for a in steps:
        key=a['model'],a['site'],a['method']
        j=int(a['step'])
        require(j not in points[key],'duplicate arrival')
        points[key][j]=a
    cases=[];observations=[];paired=[]
    for (model,site),bundle in sorted(site_map.items()):
        require(set(bundle)==set(ARMS) and all(len({r[k] for r in bundle.values()})==1
           for k in ['shape','cohort','layout','tasks']),'condition')
        blocks={a:points[model,site,a] for a in ARMS}
        common=sorted(set.intersection(*(set(r) for r in blocks.values())))
        r=bundle['base']
        label=dict(site=site,model=model,batch=group(r))
        case=dict(**label,layout=r['layout'],tasks=r['tasks'],shape=r['shape'],n=len(common))
        for a in ARMS:
            q=bundle[a]
            for k in ('strict','reason','steps','signed','selected','changed_steps','first_step','last_step','end_ms','path','trace'):
                case[a+'_'+k]=q[k]
            case[a+'_extra']=len(blocks[a])-len(common)
        for a in ARMS[1:]:
            case[a+'_delta']=int(bundle[a]['strict'])-int(r['strict'])
            for i in sorted(set(blocks['base'])&set(blocks[a])):
                paired.append(dict(**label,method=a,matched=int(i in common),**effect(blocks['base'][i],blocks[a][i])))
        cases.append(case)
        for j in common:
            item=dict(**label,step=j,inspect=int(blocks['base'][j]['inspect']),
               complete=int(all(int(v['strict']) for v in bundle.values())))
            for a in ARMS:
                for k in ['yaw_deg','err_mm','accepted','ms','changed_ticks']:
                    item[a+'_'+k]=float(blocks[a][j][k])
            observations.append(item)
    return cases,observations,paired


def stats(cases,points):
    for batch in ['all','seen','new','fit1']:
        use=lambda a:(a['model']=='sr9' if batch=='all' else a['batch']==batch)
        rows=list(filter(use,cases))
        for scope in ['all','navigation','complete']:
            matched=[r for r in points if use(r) and (scope=='all' or
                (scope=='navigation' and not r['inspect']) or (scope=='complete' and r['complete']))]
            sites=sorted(set(r['site'] for r in matched))
            for arm in ARMS:
                val=lambda k:sum(int(r[arm+'_'+k]) for r in rows)
                angle=np.array([abs(r[arm+'_yaw_deg']) for r in matched])
                mm=np.array([r[arm+'_err_mm'] for r in matched])
                bysite=defaultdict(list)
                for r,a in zip(matched,angle):bysite[r['site']].append(a-abs(r['base_yaw_deg']))
                diffs=np.array([np.mean(bysite[s]) for s in sites])
                boot=np.random.default_rng(2468).choice(diffs,(3000,len(diffs))).mean(1)
                yield dict(batch=batch,scope=scope,method=arm,maps=len(rows),coverage=len(sites),
                    completed=val('strict'),steps=val('steps'),signed=val('signed'),selections=val('selected'),
                    changed=val('changed_steps'),paired=len(matched),outside_triple=val('extra'),
                    mean_deg=angle.mean(),p95_deg=np.percentile(angle,95),max_deg=angle.max(),
                    mean_mm=mm.mean(),p95_mm=np.percentile(mm,95),max_mm=mm.max(),
                    paired_map_delta=diffs.mean(),p025=np.percentile(boot,2.5),p975=np.percentile(boot,97.5))


def summarize(paired):
    for arm in ARMS[1:]:
        for batch in ['seen','new','fit1']:
            for period in ['before','direct','after','photo']:
                rows=[r for r in paired if r['method']==arm and r['batch']==batch and r['region']==period]
                if not rows:continue
                data=dict(method=arm,batch=batch,region=period,n=len(rows),maps=len({r['site'] for r in rows}))
                for k in ['angle_delta_deg','error_delta_mm','dt_ms','xy_separation_mm','slip_delta_mm','speed_delta_mm_s']:
                    col=np.array([r[k] for r in rows])
                    data[k]=col.mean()
                    data[k+'_abs_p95']=np.percentile(abs(col),95)
                yield data


def main(src,out):
    tasks,steps=[read(src/(k+'.csv')) for k in ('任务','逐步')]
    cases,obs,pairs=compare(tasks,steps)
    require(len(cases)==130 and len({r['shape'] for r in cases})==124,'geometry')
    scores=list(stats(cases,obs));epochs=list(summarize(pairs))
    out.mkdir()
    for name,data in [('地图',cases),('共同点',obs),('成对',pairs),('汇总',scores),('跨步',epochs)]:
        csv_out(out/(name+'.csv'),data)
    for r in scores:
        if r['scope']=='all':print(r['batch'],r['method'],*[round(r[k],5) for k in
           ('completed','maps','paired','mean_deg','p95_deg','mean_mm','paired_map_delta','p025','p975')])


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
