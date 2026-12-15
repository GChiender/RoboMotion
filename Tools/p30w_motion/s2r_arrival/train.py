"""Forecast signed yaw error on verified closed-loop physical simulation branches."""
from pathlib import Path
import sys,numpy as np
from s2r_mission.branch import m,require,read,csv_out,sim
from s2r_mission import fit as old_fit
from s2r_horizon import gate
from . import forecast as F
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_arrival/main/plan.md'
def labels(root):
    x,cost,keys,rows=old_fit.examples(root)
    out=[]
    for i,(s,step,k,stage) in enumerate(keys):
        h=np.arctan2(x[i,8],x[i,9])
        y=[]
        with np.load(root/(s+'.npz')) as z:
            for a in range(5):
                hist=z[f'b{k}_{a}'][-25:]
                err=np.degrees([sim.gc.wrap(h-sim.gc.heading(q)) for q in hist])
                val=err[np.argmax(abs(err))]
                require(abs(abs(val)-float(rows[5*i+a]['yaw']))<1.e-9,'different endpoint')
                y.append(val)
        out.append(y)
    return x,cost,keys,np.array(out)

def run(root,dest):
    src=root/'视觉/到位策略01'
    x,cost,keys,y=labels(src/'物理分支')
    sid=np.array([k[0] for k in keys])
    train=np.array([k[-1]=='train' for k in keys])
    require(sum(train)==336 and len(set(sid[train]))==16 and sum(~train)==129,'data split')
    records=[]
    model=F.fit(x[train],y[train])
    for held in [*sorted(set(sid[train])),None]:
        include=train&(sid!=held)
        evaluate=(sid==held) if held else ~train
        trained=F.fit(x[include],y[include]) if held else model
        original=F.c.train(x[include],cost[include])
        for j in np.where(evaluate)[0]:
            s,step,k,stage=keys[j]
            inside,pred=F.predict(trained,x[j])
            old,eligible,gains=F.c.predict(original,x[j])
            actual=y[j]
            records.append(dict(site=s,step=step,tick=k,cohort='out_of_fold' if held else 'diagnostic',
                 n_train=int(sum(include)),inside=int(inside),eligible=int(eligible),
                 forecast_deg=pred[0],observed_deg=actual[0],residual_deg=pred[0]-actual[0],
                 fallback_if_no_prior=F.propose(0,inside,pred),
                 **{f'pred{j}':v for j,v in enumerate(pred)},**{f'true{j}':v for j,v in enumerate(actual)}))
    dest.mkdir()
    csv_out(dest/'逐图预测.csv',records)
    with (dest/'预判.npz').open('xb') as f:np.savez_compressed(f,**model)
    m.write(dest/'训练.json',dict(training=sorted(set(sid[train])),rows=int(train.sum()),diagnostic=int((~train).sum()),
        policy=m.sha(dest/'预判.npz'),plan=m.sha(PLAN),model=m.sha(Path(F.__file__)),code=m.sha(Path(__file__)),
        source=m.sha(src/'物理分支/分支.csv'),limit_deg=3.,gain=F.c.THRESHOLD,ridge=F.c.REG,
        features=F.c.LABELS,actions=F.c.ACTIONS,offline=True))
    for key in ['out_of_fold','diagnostic']:
        q=[r for r in records if r['cohort']==key]
        e=[abs(r['residual_deg']) for r in q]
        print(key,len(q),'MAE',np.mean(e),'P90',np.percentile(e,90),'P95',np.percentile(e,95))
def load(directory):
    cfg=m.load(directory/'训练.json')
    f=directory/'预判.npz'
    require(cfg['policy']==m.sha(f) and cfg['plan']==m.sha(PLAN) and cfg['model']==m.sha(Path(F.__file__))
            and cfg['code']==m.sha(Path(__file__)),'unsealed forecast')
    with np.load(f) as z:return dict(z)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
