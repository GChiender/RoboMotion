"""Train on four past events only. The review pass validates the on-disk selection."""
import json,sys
from pathlib import Path
import numpy as np
from s2r_visibility import brake_score as score
from .rr_roll import GRID,q,e,s,p,c,NEED,PLAN

FIELDS=('rr','wheel','leg','gyro','mit')
LAGS=(0,1,2,4)

def rank(rows):
    by={(r['case'],r['mode']):r for r in rows}
    NEED(set(by)=={(k,m) for k in q.TRAIN for m in GRID} and len(rows)==len(by),'development only')
    report=[]
    for m,params in GRID.items():
        ratios=np.array([[by[k,m][n]/by[k,'base'][n]for n in FIELDS]for k in q.TRAIN])
        NEED(np.isfinite(ratios).all()and ratios.min()>=0,'data')
        mean=ratios.mean(0)
        valid=all(by[k,m]['clipped']==0 and by[k,m]['closure']<.003 for k in q.TRAIN)
        eligible=valid and mean.max()<=1.03 and ratios[:,2:].max()<=1.1
        report.append(dict(mode=m,**dict(zip(('inertia','dry','damping','impratio'),params)),
                  **dict(zip(FIELDS,mean)),score=mean@[2,2,1,1,1]/7,worst_side=ratios[:,2:].max(),
                  valid=int(valid),eligible=int(eligible)))
    return [min((r for r in report if r[i]),key=lambda r:r['score'])['mode']for i in ('eligible','valid')],report

def evaluate(o,main,old,folder,cases,modes):
    world=p.s.world().world
    check=json.loads((folder/'截断.json').read_text())
    NEED(check['plan']==e.sha(PLAN),'changed plan')
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        file=folder/(k+'.npz')
        NEED(next(v['forecast']for v in check['jobs'] if v['case']==k)==e.sha(file),'forecast')
        label='dev' if k in q.TRAIN else 'review'
        last=o/('视觉/交付余量01/brake/gyro_'+label)/(k+'.npz')
        with np.load(file) as raw,np.load(last) as prev:
            z=dict(raw)
            for field in ('dense','commands','loads','H','tape'):
                np.testing.assert_array_equal(z['base_'+field],prev['per_axis_t20_'+field])
        at=r['target_board_ns'][j]
        NEED(at==z['at']and np.array_equal(z['order'],order),'event alignment')
        ids=q.ids(r,j)
        ref=r['target'][ids][:,order,:6]
        real=p.truth(r,at,order,world,z['par'])
        def post(name):
            t=r[name+'_board_ns']
            return r[name][(t>at)&(t<=at+200*q.MS)]
        imu=post('imu')
        state=post('state')[:,order]
        tj=real[3]
        NEED(len(state)==100 and len(imu)==40 and np.array_equal(real[4][:,-4:],state[:,12:,1]),'alignment')
        for mode in modes:
            a,axes,bands,ticks=score.group(k,z,real,ref,imu,mode)
            a['rr']=next(row['rmse']for row in axes if row['axis']=='RR_foot_joint' and row['band']=='all')
            for lag in LAGS:
                diff=c.sense(tj,lag,z[mode+'_dense'][:,38:42],z['prefix_t'],z['prefix_x'])-state[:,12:,1]
                a['wheel_lag'+str(lag)]=s.RMS(diff)
                a['rr_lag'+str(lag)]=s.RMS(diff[:,-1])
            NEED(abs(a['rr_lag0']-a['rr'])<1.e-12 and abs(a['wheel_lag0']-a['wheel'])<1.e-12,'identity readout')
            yield a,axes,bands,ticks,z,dict(imu=imu,imu_ns=real[1][1:],state=state,state_ns=tj,ref=ref,
                ref_ns=r['target_board_ns'][ids]-at,axes=z['axes'],at=at,H=real[0],H_ns=real[1])

def controls(best):
    by={v:k for k,v in GRID.items()}
    ablation={}
    for i,key in enumerate(('inertia','dry','damping','impratio')):
        x=list(GRID[best[0]])
        x[i]=GRID['base'][i]
        ablation[key]=by[tuple(x)]
    return list(dict.fromkeys(['base',*best,*ablation.values()])),ablation

def token(out):
    return dict(plan=e.sha(PLAN),search=e.sha(out/'开发分数.csv'),scores=e.sha(out/'开发误差.csv'),
                setup=e.sha(out/'开发截断.json'),code={path.name:e.sha(path)for path in
                   [Path(__file__),Path(c.__file__),Path(score.__file__),Path(__file__).with_name('rr_roll.py')]})

def freeze(o,main,old,folder,out):
    out.mkdir()
    rows=[r[0]for r in evaluate(o,main,old,folder,q.TRAIN,list(GRID))]
    best,report=rank(rows)
    modes,ablation=controls(best)
    obs={str(l):np.mean([r['wheel_lag'+str(l)]for r in rows if r['mode']==best[0]])for l in LAGS}
    lag=int(min(obs,key=obs.get))
    e.table(out/'开发误差.csv',rows)
    e.table(out/'开发分数.csv',report)
    e.write(out/'开发截断.json',json.loads((folder/'截断.json').read_text()))
    e.write(out/'冻结.json',dict(best=best,params=GRID[best[0]],obs=obs,lag_ticks=lag,modes=modes,
               ablation=ablation,token=token(out)))
    print('freeze',best,GRID[best[0]],obs,lag,modes)

if __name__=='__main__':freeze(*map(Path,sys.argv[1:]))
