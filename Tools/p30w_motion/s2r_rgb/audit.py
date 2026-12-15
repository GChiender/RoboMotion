"""Independent circuit scoring from the pose trace and the time of each reply."""
import csv,sys,json,gzip,math,shutil
from pathlib import Path
import numpy as np
from .inputs import require,write,sha
from .circuit import jobs


def errors(p,ms,goal,h):
    n=ms//20
    require(ms==20*n and 25<=n<=len(p),'bad time')
    w,x,y,z=p[n-1,3:7]
    angle=math.atan2(2*(z*w+x*y),w*w+x*x-y*y-z*z)
    return (math.dist(goal,p[n-1,:2]),abs(math.degrees(math.remainder(angle-h,2*math.pi))),
            max(np.hypot(*p[n-25:n,7:9].T)),max(np.abs(p[n-25:n,12])))


def inspect(stage,row):
    sid=row['id']
    with gzip.open(stage/(sid+'.json.gz'),'rt') as f:d=json.load(f)
    r=d['result']
    with np.load(stage/(sid+'.npz')) as a:
        p=a['plant']
        n=len(p)
        require(p.shape==(n,45) and a['mit'].shape==(n,16,6) and len(set(a['axis']))==16
            and all(np.isfinite(a[k]).all() for k in a.files if k!='axis'),'dimensions')
        events=d['events']
        require([v['ms'] for v in events]==list(range(0,n*20+1,200)),'event period')
        for v in events:
            i=v['ms']//20
            if v['truth'] or not v['permit']:
                require(not v['permit'] and not np.any(a['requested'][i:i+10]),'unexpected movement')
        if r['trip_ms'] is not None:
            require(not np.any(a['requested'][r['trip_ms']//20:]),'trip ignored')
    require(r==json.loads((stage/(sid+'.json')).read_text()) and all(r[k]==row[k] for k in r if k in row),'result')
    require(len(d['feedback'])==r['receipts'] and sum(v['accepted'] for v in d['feedback'])==r['accepted'],'count')
    for i,receipt in enumerate(d['feedback']):
        require(i==receipt['index'],'waypoint')
        _,goal,h,_=d['tasks'][i]
        err=errors(p,receipt['ms'],goal,h)
        np.testing.assert_allclose(err,[receipt[k] for k in ('pos','ang','velocity','omega')],rtol=0,atol=1e-9)
        ok=all(e<=m for e,m in zip(err,[.08,5,.01,.05]))
        require(ok==receipt['accepted'],'acceptance')
    require(row['validated']==(events[-1]['complete'] and len(d['tasks'])==r['accepted'] and
        len(r['images'])==3 and all(v['predicted']==v['expected'] for v in r['images']) and
        row['wheels']==4 and not row['contact_issue'] and r['collision'] is None and
        r['min_person_gap_m']>0 and r['stop_ms']<=2200 and r['resume_after_clear_ms']>=2000),'status')
    return d


def run(stage,dest,case_list=None):
    rows=json.loads((stage/'summary.json').read_text())
    require([(s['id'],mu) for s,mu in (jobs() if case_list is None else case_list)]==[(r['id'],r['mu']) for r in rows],'job list')
    docs=[]
    for r in rows:
        key=f"mu_{round(r['mu']*100):03d}"
        folder=stage/key
        d=inspect(folder,r)
        docs.append((key,r['id'],d))
        r.update(ticks=round(r['sim_s']*50),events=len(d['events']))
    dest.mkdir()
    for key,sid,d in docs:
        base=stage/key
        output=dest/key
        output.mkdir(exist_ok=True)
        write(output/(sid+'.json'),d)
        for name in [sid+'.npz',*(i['file'] for i in d['result']['images'])]:
            require(Path(name).name==name and name.startswith(sid),'source name')
            shutil.copyfile(base/name,output/name)
            require(sha(base/name)==sha(output/name),'copy')
    write(dest/'plan.json',json.loads((stage/'plan.json').read_text()))
    write(dest/'summary.json',rows)
    with (dest/'整圈巡检.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mu in sorted(set(x['mu'] for x in rows)):
        part=[x for x in rows if x['mu']==mu]
        print(mu,sum(x['validated'] for x in part),{k:sum(x[k] for x in part)
            for k in ('actions','receipts','accepted','checks','ticks','events')},
            [(x['id'],x['reason'],x['accepted']) for x in part if not x['validated']])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
