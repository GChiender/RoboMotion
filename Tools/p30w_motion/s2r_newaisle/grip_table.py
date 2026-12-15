"""Aggregate at motion level and keep the common compatible first crossings separate."""
import csv,sys
from pathlib import Path
from statistics import mean
from .grip import FIT

def summary(dest):
    def get(k):
        with (dest/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    def group(r):
        return 'D' if r['clip'].startswith('D') else 'fit' if r['clip'] in FIT else 'C'
    def avg(x,k):return mean(float(r[k]) for r in x)
    def key(r):return r['clip'],r['axis']
    modes=('0.0','0.01','8.0','taper')
    def keys(name):
        allrows=get(name)
        return {m:([r for r in allrows if r['arm']==m] if m!='taper' else get('衰减'+name)) for m in modes}
    trajectory,hold,wheels,start=map(keys,['自由','保持','检验','初动'])
    common=set.intersection(*({key(r) for r in start[m] if int(r['compatible'])} for m in modes))
    rows=[]
    for g in ('fit','C','allC','D'):
        for m in modes:
            def use(data):return [r for r in data[m] if (group(r)!='D' if g=='allC' else group(r)==g)]
            f=use(trajectory)
            e=use(start)
            if len(f)*4!=len(e):raise ValueError('incomplete')
            n=[r for r in e if key(r) in common]
            deltas=[abs(float(r['diff_ms'])) for r in e if r['diff_ms']]
            result=dict(group_id=g,arm=m,clips=len(f),seen=len(deltas),open_mae=mean(deltas),
                        compatible=sum(int(x['compatible']) for x in e),matched=len(n),
                        compatible_mae=mean(abs(float(x['diff_ms'])) for x in n) if n else None,
                        within=sum(x['screen']=='within' for x in e),
                        **{k:avg(f,k) for k in ('wheel_rmse','leg_rmse','gyro_rmse','tilt_rmse_deg','yaw_rmse_deg')})
            for phase in ('fixed','free'):
                sec=[r for r in use(hold) if r['phase']==phase]
                w=[r for r in use(wheels) if r['phase']==phase]
                if len(w)!=4*len(sec):raise ValueError('coverage')
                for k in ('wheel_rmse','calf_rmse','leg_rmse','gyro_rmse','tilt_rmse_deg'):
                    result[phase+'_'+k]=avg(sec,k) if sec else None
                for k in ('extra','miss'):
                    result[phase+'_'+k]=sum(int(x[k]) for x in w) if w else None
                result[phase+'_hits']=sum(bool(x['sim_first_ms']) for x in w) if w else None
            rows.append(result)
    return rows
if __name__=='__main__':
    path=Path(sys.argv[1])
    rows=summary(path)
    with (path/'汇总.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
