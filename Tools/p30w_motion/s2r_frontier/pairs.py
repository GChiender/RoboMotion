"""Compare each deployment-free simulation to the same fixed reference."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from s2r_margin import compare,experiment
from s2r_mission.branch import csv_out,read,m,require
from . import batch

def select(rows,sites,model,method):
    chosen=[r for r in rows if r['model']==model and r['method']==method and r['site'] in sites]
    require(len(chosen)==len(sites) and {r['site'] for r in chosen}==sites,'incomplete pair')
    return {r['site']:r for r in chosen}

def run(o,root,out,n):
    history=read(o/'视觉/停靠裕量01/对照/全组.csv')
    for r in history:
        r.update(path=r['source'],arm=r['method'])
    jobs=[];scores=[];routes=[]
    for part in ['历史','新图']:
        records=read(root/(part+'核验')/'任务.csv')
        maps=m.load(root/part/'地图.json')
        sites=set(maps)
        plan=batch.trials(part,maps)
        require([(r['site'],r['model'],r['method']) for r in records]==plan,'order')
        for model in sorted({r['model'] for r in records}):
            variants={r['method'] for r in records if r['model']==model}
            prior=part=='历史'
            arms=['base','straight',*sorted(variants-{'base','straight'})]
            base=select(history if prior else records,sites,model,'base')
            for kind in arms:
                archived=prior and kind in ['straight','base']
                trial=select(history if archived else records,sites,model,'common' if archived and kind=='straight' else kind)
                gained=[];lost=[];failed=[]
                for site in sorted(sites):
                    a,b=base[site],trial[site]
                    change=int(b['strict'])-int(a['strict'])
                    if change==1:gained.append(site)
                    if change==-1:lost.append(site)
                    if not int(b['strict']):failed.append(site)
                    if kind!='base' and not archived:
                        jobs.append((o if prior else root,root,a,b,kind))
                    routes.append(dict(part=part,model=model,method=kind,site=site,label=maps[site]['label'],
                        reference=a['trace'],trace=b['trace'],source=b['path'],historical=int(archived),change=change,
                        **{k:b[k] for k in ['strict','steps','tasks','reason','end_ms','signed','photos','review_ms',
                            'home_mm','clearance_m','speed_final_mm_s','spin_final','applied_ms','peak_nm']}))
                scores.append(dict(part=part,model=model,method=kind,count=len(sites),passes=len(sites)-len(failed),
                    affected=sum(base[s]['trace']!=trial[s]['trace'] for s in sites),
                    improved=' '.join(gained),lost=' '.join(lost),failed=' '.join(failed),
                    minimum_clearance=min(float(b['clearance_m']) for b in trial.values()),
                    interventions=sum(bool(x['applied_ms']) for x in trial.values()),
                    **{k:sum(int(b[k]) for b in trial.values()) for k in ['steps','tasks','signed','photos','end_ms']}))
    require(len(routes)==272 and len(jobs)==188 and len(scores)==14,'matrix')
    with ProcessPoolExecutor(n) as pool:
        links=list(pool.map(compare.verify_match,jobs))
    out.mkdir()
    for file,rows in [('对照',routes),('统计',scores),('前缀',links)]:csv_out(out/(file+'.csv'),rows)
    for r in scores:print(r['part'],r['model'],r['method'],r['passes'],r['affected'],r['failed'])

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
