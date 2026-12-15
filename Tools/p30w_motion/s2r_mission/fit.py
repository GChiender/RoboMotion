"""Fit only on the declared simulation training cohort. Store per-encounter decisions."""
import sys
from pathlib import Path
import numpy as np
from . import branch as b,controller as c
from .branch import m,require,csv_out,read

def examples(src):
    spec=m.load(src/'冻结.json')
    require(spec['code']==b.files() and tuple(spec['sites'])==b.SITES,'source')
    rows=read(src/'分支.csv')
    require(len(rows)%5==0,'missing arm')
    bysite={s['site']:s for s in read(src/'来源.csv')}
    for site in b.SITES:
        f=src/(site+'.npz')
        require(m.sha(f)==bysite[site]['receipt'],'outcomes')
        records=[a for a in rows if a['site']==site]
        require(len(records)==5*int(bysite[site]['kept']),'partitions')
        with np.load(f,allow_pickle=False) as z:
            require(len(z.files)==len(records),'trajectory inventory')
            for a in records:
                u=z['b'+a['k']+'_'+a['arm']]
                require(u.shape==(int(a['ticks']),20) and np.isfinite(u).all(),'trajectory')
                require(float(a['wheel_nm'])==u[:,-1].max(),'torque')
    xx=[];yy=[];keys=[]
    for j in range(0,len(rows),5):
        group=rows[j:j+5]
        key=group[0]
        stage='train' if key['site'] in b.SITES[:16] else 'audit'
        require(all(int(r['arm'])==a and r['stage']==stage and
            all(r[k]==key[k] for k in ('site','step','k',*c.LABELS)) and
            float(r['cost'])==b.cost({v:float(r[v]) for v in ['invalid','outside','yaw','dist_mm']},c.ACTIONS[a])
            for a,r in enumerate(group)),'contrast')
        keys.append((key['site'],int(key['step']),int(key['k']),stage))
        xx.append([float(key[k]) for k in c.LABELS])
        yy.append([float(r['cost']) for r in group])
    return np.array(xx),np.array(yy),keys,rows

def run(src,dest):
    x,cost,keys,rows=examples(src)
    train=np.array([k[-1]=='train' for k in keys])
    require(set(k[0] for k in keys)==set(b.SITES),'cohort')
    model=c.train(x[train],cost[train])
    dest.mkdir()
    file=dest/'policy.npz'
    with file.open('xb') as fp:np.savez_compressed(fp,**model)
    info=dict(branches=m.sha(src/'分支.csv'),frozen=m.sha(src/'冻结.json'),model=m.sha(file),
        cohorts={k:int(sum(q[-1]==k for q in keys)) for k in ('train','audit')},
        code=m.sha(Path(__file__)),features=c.LABELS,actions=c.ACTIONS,lambda_ridge=c.REG,entry=c.THRESHOLD)
    m.write(dest/'冻结.json',info)
    result=[]
    for i,(s,step,k,stage) in enumerate(keys):
        arm,eligible,gains=c.predict(model,x[i])
        base,r=rows[i*5],rows[i*5+arm]
        result.append(dict(site=s,step=step,k=k,stage=stage,inside=int(eligible),arm=arm,
            improvement=gains[arm],applied=c.ACTIONS[arm],original=cost[i,0],actual=cost[i,arm],
            best=cost[i].min(),true_gain=cost[i,0]-cost[i,arm],yaw_old=base['yaw'],yaw=r['yaw'],
            mm_old=base['dist_mm'],mm=r['dist_mm'],invalid_old=base['invalid'],invalid=r['invalid'],
            outside_old=base['outside'],outside=r['outside']))
    csv_out(dest/'策略选择.csv',result)
    for stage in ('train','audit'):
        part=[r for r in result if r['stage']==stage]
        print(stage,len(part),sum(r['inside'] for r in part),sum(r['arm']!=0 for r in part))
        print({k:round(float(np.mean([float(r[k]) for r in part])),5) for k in
           ('original','actual','best','true_gain','yaw_old','yaw','invalid_old','invalid','outside_old','outside')})

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
