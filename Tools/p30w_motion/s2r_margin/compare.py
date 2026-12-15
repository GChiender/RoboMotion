"""Side-by-side outcomes with no per-layout policy selection. Preserve censored trials."""
import sys,collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from s2r_mission.branch import m,require,csv_out,read
from .experiment import HISTORY,PROBES

ARMS=['base','both','late','common']


def verify_match(job):
    base,dest,reference,cur,mode=job
    path=base/reference['path']
    new=dest/cur['path']
    require(path.is_file() and new.is_file() and m.sha(path)==reference['trace'] and
            m.sha(new)==cur['trace'],'route path')
    with np.load(path) as a,np.load(new) as b:
        n=min(len(a['plant']),len(b['plant']))
        require(np.array_equal(a['warm'],b['warm']),'warmup')
        first=n
        if mode=='clock':
            n=529400//20
            require(min(len(a['plant']),len(b['plant']))>n,'not extended')
            first=n
        else:
            x,y=a['mit'][:n],b['mit'][:n]
            changes=np.flatnonzero(np.any(x!=y,axis=(1,2)))
            if len(changes):
                first=int(changes[0])
                delta=y[first]-x[first]
                require(not delta[:12].any() and not delta[12:,[0,1,3,4,5]].any()
                        and np.max(abs(b['command'][first]))<=1.e-10 and np.array_equal(a['command'][first],b['command'][first])
                        and np.array_equal(a['observations'][first],b['observations'][first]),'first intervention')
            else:require(a['plant'].shape==b['plant'].shape,'time changed')
        require(all(np.array_equal(a[f][:first],b[f][:first]) for f in
                       ['mit','plant','command','requested','observations','torques']),'history changed')
        if mode!='clock':
            require((first==n and cur['applied_ms']=='') or (first<n and int(cur['applied_ms'])==first*20),'first time')
        return dict(site=cur['site'],model=cur['model'],test=mode,arm=cur['arm'],verified_ticks=first,
                    same=int(cur['trace']==reference['trace']),before=reference['trace'],after=cur['trace'])


def select(rows,arm,model='sr9',case='normal'):
    use=[a for a in rows if (a['arm'],a['model'],a['condition'])==(arm,model,case)]
    mapping={r['site']:r for r in use}
    require(len(use)==len(mapping),'duplicates')
    return mapping


def summary(arm,batch,data,ref):
    require(set(data)==set(ref),'incomplete comparison')
    success={s for s,r in data.items() if int(r['strict'])}
    old={s for s,r in ref.items() if int(r['strict'])}
    join=lambda sites:' '.join(sorted(sites))
    stats={k:sum(int(r[k]) for r in data.values()) for k in ('steps','tasks','signed','photos','end_ms','invalid_steps','invalid_restarts','over_steps')}
    return dict(arm=arm,model=batch,sites=len(data),complete=len(success),improved=join(success-old),
        lost=join(old-success),remaining=join(set(data)-success),
        changed=sum(q['trace']!=ref[s]['trace'] for s,q in data.items()),**stats)


def main(o,dest,out,n):
    raw=[a for a in read(o/HISTORY/'核验/任务.csv') if a['method']=='base' and a['model']=='sr9']
    base={a['site']:a for a in raw}
    data,stress,late,common,extend=[read(dest/(tag+'核验')/'任务.csv') for tag in ('全图','压力','按需','共模','时序延长')]
    require([len(a) for a in (data,stress,late,common,extend)]==[136,36,142,57,3],'coverage')
    require(len(base)==len(raw)==124,'baseline')
    full={'base':base,'both':select(data,'both'),'late':select(late,'late'),'common':select(common,'late')}
    paired={'base':select(stress,'base','fit1'),'both':select(stress,'both','fit1'),
            'late':select(late,'late','fit1'),'common':select(common,'late','fit1')}
    proof=read(dest/'共模/筛选.csv')
    require(len(proof)==124 and len({a['site'] for a in proof})==124,'selection')
    for r in proof:
        site=r['site']
        require(int(r['reuse'])==(site not in full['common']) and (int(r['eligible'])==0)==bool(int(r['reuse']))
                and r['trace']==base[site]['trace'],'clipped stop')
        if int(r['reuse']):full['common'][site]=base[site]
    tasks=[];links=[];agg=[]
    for model,collection in [('sr9',full),('fit1',paired)]:
        for method,runs in collection.items():
            agg.append(summary(method,model,runs,collection['base']))
            for s,r in sorted(runs.items()):
                prior=collection['base'][s];reused=r is prior and model=='sr9'
                path=r['path'] if reused else str(Path('视觉/停靠裕量01')/r['path'])
                tasks.append(dict(site=s,model=model,method=method,source=path,reused=int(reused),trace=r['trace'],
                    outcome=int(r['strict'])-int(prior['strict']),**{k:r[k] for k in ('layout','strict','reason','steps','tasks',
                    'photos','signed','end_ms','review_ms','stable','home_mm','clearance_m','speed_final_mm_s','spin_final')},
                    applied_ms=r.get('applied_ms'),peak_nm=r.get('peak_nm'),hold_active=r.get('active')))
                if method!='base' and not reused:
                    links.append((o if model=='sr9' else dest,dest,prior,r,method))
    faults=[]
    for r in stress+late+common:
        if r['condition']=='normal':continue
        op='common' if r['batch']=='共模' else r['arm']
        require(r['restart']=='' and r['review_ms'] and r['strict']=='','unexpected restart')
        faults.append(dict(site=r['site'],method=op,injection=r['condition'],**{k:r[k] for k in
             ('reason','onset','lag_ms','alarm_mm','drift_alarm','imu_alarm','review_ms','peak_mm','trace')}))
    require(len(faults)==32,'faults')
    for r in extend:
        s=full[r['arm']]['P11']
        require(s['reason']=='trace_end','missing trace censor')
        links.append((o if r['arm']=='base' else dest,dest,s,r,'clock'))
    with ProcessPoolExecutor(n) as pool:result=list(pool.map(verify_match,links))
    require(len(result)==320,'prefixes')
    out.mkdir()
    for name,rows in [('全组',tasks),('统计',agg),('首变',result),('故障',faults)]:csv_out(out/(name+'.csv'),rows)
    for r in agg:print(r['arm'],r['model'],r['complete'],'improved',r['improved'],'lost',r['lost'],'still',r['remaining'])

if __name__=='__main__':main(*map(Path,sys.argv[1:-1]),int(sys.argv[-1]))
