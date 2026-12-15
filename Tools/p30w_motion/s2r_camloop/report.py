"""Score all D-clock conditions including review and incomplete episodes."""
import csv,sys,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import audit
from .timing import HERE,BASE,PROFILES
from .audit import prev,sha,load,require,csvrows
from s2r_newaisle.design import IDS

def save(folder,name,values):
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader();w.writerows(values)

def work(entry):
    root,job=entry
    audit.HERE=root
    return audit.trial(job)

def assemble(dest,root=HERE):
    require(sha(prev.HERE.parent/'SHA256SUMS')==BASE,'parent')
    parents=[r for r in csvrows(prev.HERE/'巡检/执行.csv') if r['arm']=='4']
    old={r['site']:r for r in csvrows(prev.HERE/'巡检/工单.csv')}
    earlier={r['site']:r for r in csvrows(prev.HERE/'巡检/横穿.csv') if r['distance']=='1.2' and r['arm']=='4'}
    require(list(IDS)==[r['site'] for r in parents]==list(old) and len(earlier)==32,'batch')
    jobs=[(root,(pr,r['site'],r)) for r in parents for pr in PROFILES]
    with ProcessPoolExecutor(9) as pool:results=list(pool.map(work,jobs))
    runs=[];zones=[];stops=[];orders=[]
    for r,vis,z in results:
        runs.append(r);stops.extend(vis)
        if z:
            last=earlier[r['site']]
            require(last['trace']==r['parent_trace'],'paired')
            for k in ('body_stop_ms','cmd_stop_ms','inside50_ms','body_before_ms','gap_mm'):
                z['old_'+k]=float(last[k])
                z['delta_'+k]=z[k]-float(last[k]) if z[k] is not None else None
            zones.append(z)
    for s in IDS:
        group=[r for r in runs if r['site']==s]
        require([r['profile'] for r in group]==list(PROFILES),'profiles')
        a,b,c=group
        both=int(old[s]['combined'])
        orders.append(dict(site=s,mode=c['mode'],shape_sha256=c['shape_sha256'],route_sha=c['route_sha'],
            prior_both=both,native=a['approved'],edge20=b['approved'],edge10=c['approved'],
            device=0,status='REVIEW' if not a['approved'] or not both else 'SIMULATION_ONLY',
            fast_result='SIMULATION_ONLY' if both and c['approved'] else 'REVIEW'))
    dest.mkdir(parents=True)
    for name,values in [('执行',runs),('到站',stops),('横穿',zones),('工单',orders),('相位',audit.sweep())]:
        save(dest,name,values)
    for p in PROFILES:
        batch=[r for r in runs if r['profile']==p]
        print(p,len(batch),sum(r['complete'] for r in batch),sum(r['approved'] for r in batch))
    print(len(stops),len(zones),sum(r['pixels'] for r in runs))
if __name__=='__main__':assemble(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
